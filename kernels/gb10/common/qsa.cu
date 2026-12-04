// SPDX-License-Identifier: AGPL-3.0-only

// Qwen Sparse Attention (QSA) indexer for Qwen3.8-Flash-Next (qwen4_exp).
//
// An attention layer does not attend to its whole context. Tokens are grouped
// in blocks of `ratio`; every complete block has one index key (the mean of
// its tokens' raw keys, normalised and rotated to the block's first
// position). A query scores all complete blocks it can see,
//     score(b) = sum over index heads of relu(q_head . key_b),
// keeps the `topk` best and attends to their tokens plus the tokens of the
// incomplete block at the end (which includes the query's own token unless
// that token completes a block). While at most `topk` blocks are visible this
// is ordinary causal attention.
//
// Index data lives next to the KV cache, addressed by the same physical
// block ids ("aux plane"):
//     [ratio, D] BF16             raw keys of the block of `ratio` tokens
//                                 that is being filled (slot = pos % ratio)
//     [kv_block_size / ratio, D]  index key of every complete block, BF16 or
//                                 FP8 E4M3 (`key_fp8`)
// kv_block_size is a multiple of `ratio`, so a block of `ratio` tokens never
// straddles two KV blocks. A raw key is needed only until its block of
// `ratio` tokens is complete, so one such block of raw keys per KV block is
// enough. The tokens of one call have consecutive positions.
//
// Decode step of one token, in this order on one stream (the first two
// also take many tokens at once for prefill):
//     qsa_index_raw     store the raw keys
//     qsa_index_pool    complete the index key of every finished block
//     qsa_score         scores of all visible blocks
//     qsa_select        the selected blocks
//     qsa_gather        copy the selected tokens' K/V into a contiguous
//                       scratch cache for the paged attention kernel
//                       (qsa_gather_nvfp4: dequantise them from an NVFP4
//                       cache)
//
// Formulas follow the published reference model (Qwen4ExpTextQSAIndexer).

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define QSA_BLOCK 256
#define QSA_MAX_D 256
#define QSA_MAX_HEADS 8
#define QSA_SELECT_BLOCK 1024

__device__ __forceinline__ float qsa_r16(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

// FP4 E2M1: magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6; bit 3 is the sign.
__device__ __forceinline__ float qsa_e2m1(unsigned int n) {
    const unsigned int e = (n >> 1) & 0x3;
    const unsigned int m = n & 0x1;
    const float v = e ? scalbnf((float)(2u + m), (int)e - 2) : 0.5f * (float)m;
    return (n & 0x8) ? -v : v;
}
// FP8 E4M3 (sign 1, exponent 4 bias 7, mantissa 3); NaN codes read as zero.
__device__ __forceinline__ float qsa_e4m3(unsigned int b) {
    const unsigned int e = (b >> 3) & 0xF;
    const unsigned int m = b & 0x7;
    const int mant = ((b & 0x7F) == 0x7F) ? 0 : (int)((e ? 8u : 0u) + m);
    const float v = scalbnf((float)mant, (int)(e ? e : 1u) - 10);
    return (b & 0x80) ? -v : v;
}

// Rotary embedding on the first `rot` dims of x (pairs (i, i + rot/2)),
// in place, BF16-rounded like the activations it replaces.
__device__ void qsa_rope_thread(float* x, unsigned int tid, unsigned int rot, float pos, float theta) {
    if (tid >= rot / 2) return;
    // Angle in double precision, as the shared rope kernel computes it.
    const double ang = (double)pos * pow((double)theta, -2.0 * (double)tid / (double)rot);
    const float s = (float)sin(ang), c = (float)cos(ang);
    const float a = x[tid], b = x[tid + rot / 2];
    x[tid] = qsa_r16(a * c - b * s);
    x[tid + rot / 2] = qsa_r16(b * c + a * s);
}

// ── qsa_index_raw ──
// Keeps the raw keys a later call still needs: those of the incomplete block
// the call ends in. (Blocks completed within the call are pooled from `qk`.)
// Grid: (T,1,1)  Block: (256,1,1).
extern "C" __global__ void qsa_index_raw(
    const __nv_bfloat16* __restrict__ qk,       // [T, (heads + 1) * D], raw key last
    __nv_bfloat16* __restrict__ aux,            // aux plane of this layer
    const int* __restrict__ block_table,        // physical KV block per logical block
    const unsigned int* __restrict__ positions, // [T] position of each token
    const unsigned long long aux_block_bytes,
    const unsigned int kv_block_size,
    const unsigned int D,
    const unsigned int heads,
    const unsigned int ratio
) {
    const unsigned int pos = positions[blockIdx.x];
    const unsigned int end = positions[gridDim.x - 1] + 1;
    if (pos < end - end % ratio) return; // its block is complete after this call
    __nv_bfloat16* blk = (__nv_bfloat16*)((char*)aux
        + (size_t)block_table[pos / kv_block_size] * aux_block_bytes);
    const __nv_bfloat16* raw = qk + (size_t)blockIdx.x * (heads + 1) * D + (size_t)heads * D;
    for (unsigned int d = threadIdx.x; d < D; d += QSA_BLOCK) {
        blk[(size_t)(pos % ratio) * D + d] = raw[d];
    }
}

// ── qsa_index_pool ──
// For every token of the call that completes a block of `ratio` tokens:
// the block's index key = mean of its raw keys, normalised, rotated to the
// block's first position. A raw key comes from `qk` if its token belongs to
// this call, else from the aux plane (an earlier call's qsa_index_raw).
// Other tokens do nothing.
// Grid: (T,1,1)  Block: (256,1,1).  D <= 256.
extern "C" __global__ void qsa_index_pool(
    const __nv_bfloat16* __restrict__ qk,       // [T, (heads + 1) * D], raw key last
    const __nv_bfloat16* __restrict__ k_norm_w, // [D], weight (1 + w)
    __nv_bfloat16* __restrict__ aux,
    const int* __restrict__ block_table,
    const unsigned int* __restrict__ positions, // [T]
    const unsigned long long aux_block_bytes,
    const unsigned int kv_block_size,
    const unsigned int ratio,
    const unsigned int D,
    const unsigned int rot,
    const float theta,
    const float eps,
    const unsigned int heads,
    const unsigned int key_fp8
) {
    __shared__ float x[QSA_MAX_D];
    __shared__ float red[QSA_BLOCK];
    const unsigned int tid = threadIdx.x;
    const unsigned int pos = positions[blockIdx.x];
    if ((pos + 1) % ratio != 0) return;
    __nv_bfloat16* blk = (__nv_bfloat16*)((char*)aux
        + (size_t)block_table[pos / kv_block_size] * aux_block_bytes);
    const unsigned int in_blk = pos % kv_block_size;

    float acc = 0.0f;
    for (unsigned int d = tid; d < D; d += QSA_BLOCK) {
        float sum = 0.0f;
        for (unsigned int j = 0; j < ratio; ++j) {
            const __nv_bfloat16* raw = blockIdx.x >= j
                ? qk + (size_t)(blockIdx.x - j) * (heads + 1) * D + (size_t)heads * D
                : blk + (size_t)((pos - j) % ratio) * D;
            sum += __bfloat162float(raw[d]);
        }
        const float m = qsa_r16(sum / (float)ratio);
        x[d] = m;
        acc += m * m;
    }
    red[tid] = acc;
    __syncthreads();
    for (unsigned int s = QSA_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const float rs = rsqrtf(red[0] / (float)D + eps);
    for (unsigned int d = tid; d < D; d += QSA_BLOCK) {
        x[d] = qsa_r16(x[d] * rs * (1.0f + __bfloat162float(k_norm_w[d])));
    }
    __syncthreads();
    qsa_rope_thread(x, tid, rot, (float)(pos + 1 - ratio), theta);
    __syncthreads();
    __nv_bfloat16* keys = blk + (size_t)ratio * D;
    const size_t at = (size_t)(in_blk / ratio) * D;
    for (unsigned int d = tid; d < D; d += QSA_BLOCK) {
        if (key_fp8) {
            ((__nv_fp8_storage_t*)keys)[at + d] =
                __nv_cvt_float_to_fp8(x[d], __NV_SATFINITE, __NV_E4M3);
        } else {
            keys[at + d] = __float2bfloat16(x[d]);
        }
    }
}

// ── qsa_score ──
// scores[b] for every visible complete block b < (pos + 1) / ratio.
// Grid: (ceil(max_blocks / 256), queries, 1)  Block: (256,1,1).  heads * D <= 2048.
// Query q = blockIdx.y reads qk + q * qk_stride and positions[q], writes
// scores + q * scores_stride (one query: strides unused).
extern "C" __global__ void qsa_score(
    const __nv_bfloat16* __restrict__ qk,       // [(heads + 1) * D], queries first
    const __nv_bfloat16* __restrict__ q_norm_w, // [D], weight (1 + w)
    const __nv_bfloat16* __restrict__ aux,
    const int* __restrict__ block_table,
    const unsigned int* __restrict__ positions,
    float* __restrict__ scores,                 // [max_blocks]
    const unsigned long long aux_block_bytes,
    const unsigned int kv_block_size,
    const unsigned int ratio,
    const unsigned int D,
    const unsigned int heads,
    const unsigned int rot,
    const float theta,
    const float eps,
    const unsigned int key_fp8,
    const unsigned int qk_stride,
    const unsigned int scores_stride
) {
    __shared__ float q[QSA_MAX_HEADS * QSA_MAX_D];
    __shared__ float red[QSA_BLOCK];
    qk += (size_t)blockIdx.y * qk_stride;
    positions += blockIdx.y;
    scores += (size_t)blockIdx.y * scores_stride;
    const unsigned int tid = threadIdx.x;
    const unsigned int pos = positions[0];
    const unsigned int visible = (pos + 1) / ratio;
    const unsigned int first = blockIdx.x * QSA_BLOCK;
    if (first >= visible) return;

    // Queries: per-head RMS norm (1 + w), then rotation at the token's position.
    for (unsigned int h = 0; h < heads; ++h) {
        float acc = 0.0f;
        for (unsigned int d = tid; d < D; d += QSA_BLOCK) {
            const float v = __bfloat162float(qk[(size_t)h * D + d]);
            acc += v * v;
        }
        red[tid] = acc;
        __syncthreads();
        for (unsigned int s = QSA_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            __syncthreads();
        }
        const float rs = rsqrtf(red[0] / (float)D + eps);
        __syncthreads();
        for (unsigned int d = tid; d < D; d += QSA_BLOCK) {
            q[h * D + d] = qsa_r16(__bfloat162float(qk[(size_t)h * D + d]) * rs
                * (1.0f + __bfloat162float(q_norm_w[d])));
        }
        __syncthreads();
        qsa_rope_thread(q + h * D, tid, rot, (float)pos, theta);
        __syncthreads();
    }

    const unsigned int b = first + tid;
    if (b >= visible) return;
    const unsigned int tok = b * ratio;
    const __nv_bfloat16* keys = (const __nv_bfloat16*)((const char*)aux
        + (size_t)block_table[tok / kv_block_size] * aux_block_bytes) + (size_t)ratio * D;
    const size_t at = (size_t)((tok % kv_block_size) / ratio) * D;
    float score = 0.0f;
    for (unsigned int h = 0; h < heads; ++h) {
        float dot = 0.0f;
        for (unsigned int d = 0; d < D; ++d) {
            const float key = key_fp8
                ? qsa_e4m3(((const unsigned char*)keys)[at + d])
                : __bfloat162float(keys[at + d]);
            dot += q[h * D + d] * key;
        }
        score += fmaxf(dot, 0.0f);
    }
    scores[b] = score;
}

// ── qsa_select ──
// selected[0 .. count) = the blocks to attend: all visible ones if there are
// at most `topk`, else the `topk` highest scores (ties: lower block first).
// Scores are sums of relu terms, i.e. non-negative, so their bit patterns
// order like the values.
// Grid: (1, queries, 1)  Block: (1024,1,1). Query q = blockIdx.y reads
// scores + q * scores_stride and positions[q], writes selected +
// q * selected_stride and count[q].
extern "C" __global__ void qsa_select(
    const float* __restrict__ scores,           // [max_blocks]
    const unsigned int* __restrict__ positions,
    int* __restrict__ selected,                 // [topk]
    int* __restrict__ count,                    // [1]
    const unsigned int ratio,
    const unsigned int topk,
    const unsigned int scores_stride,
    const unsigned int selected_stride
) {
    scores += (size_t)blockIdx.y * scores_stride;
    positions += blockIdx.y;
    selected += (size_t)blockIdx.y * selected_stride;
    count += blockIdx.y;
    __shared__ unsigned int cnt[QSA_SELECT_BLOCK];
    __shared__ unsigned int cnt_eq[QSA_SELECT_BLOCK];
    __shared__ unsigned int prefix;
    const unsigned int tid = threadIdx.x;
    const unsigned int visible = (positions[0] + 1) / ratio;
    if (visible <= topk) {
        for (unsigned int b = tid; b < visible; b += QSA_SELECT_BLOCK) selected[b] = (int)b;
        if (tid == 0) count[0] = (int)visible;
        return;
    }
    // Contiguous share of the blocks per thread keeps the output ordered.
    const unsigned int per = (visible + QSA_SELECT_BLOCK - 1) / QSA_SELECT_BLOCK;
    const unsigned int lo = tid * per;
    const unsigned int hi = min(lo + per, visible);
    const unsigned int* bits = (const unsigned int*)scores;

    // Largest threshold T with at least `topk` scores >= T: bit by bit.
    if (tid == 0) prefix = 0;
    __syncthreads();
    for (int bit = 31; bit >= 0; --bit) {
        const unsigned int cand = prefix | (1u << bit);
        unsigned int c = 0;
        for (unsigned int b = lo; b < hi; ++b) c += bits[b] >= cand;
        cnt[tid] = c;
        __syncthreads();
        for (unsigned int s = QSA_SELECT_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) cnt[tid] += cnt[tid + s];
            __syncthreads();
        }
        if (tid == 0 && cnt[0] >= topk) prefix = cand;
        __syncthreads();
    }
    const unsigned int thr = prefix;

    // Exclusive prefix sums of "above" and "equal" counts over the threads.
    unsigned int above = 0, equal = 0;
    for (unsigned int b = lo; b < hi; ++b) {
        above += bits[b] > thr;
        equal += bits[b] == thr;
    }
    cnt[tid] = above;
    cnt_eq[tid] = equal;
    __syncthreads();
    if (tid == 0) {
        unsigned int a = 0, e = 0;
        for (unsigned int t = 0; t < QSA_SELECT_BLOCK; ++t) {
            const unsigned int ta = cnt[t], te = cnt_eq[t];
            cnt[t] = a;
            cnt_eq[t] = e;
            a += ta;
            e += te;
        }
        prefix = a; // total above the threshold (< topk)
        count[0] = (int)topk;
    }
    __syncthreads();
    const unsigned int total_above = prefix;
    unsigned int a = cnt[tid], e = cnt_eq[tid];
    for (unsigned int b = lo; b < hi; ++b) {
        if (bits[b] > thr) {
            selected[a++] = (int)b;
        } else if (bits[b] == thr) {
            if (total_above + e < topk) selected[total_above + e] = (int)b;
            ++e;
        }
    }
}

// ── qsa_gather ──
// Copies the K/V rows of the selected tokens into a contiguous scratch cache:
// rows [0, count * ratio) are the selected blocks' tokens, followed by the
// tokens of the incomplete block at the end. tokens[0] = number of rows.
// Grid: (topk + 1, queries, 1)  Block: (256,1,1). Query q = blockIdx.y
// reads selected + q * selected_stride, count[q], positions[q] and writes
// k_out/v_out + q * out_stride and tokens[q].
extern "C" __global__ void qsa_gather(
    const int* __restrict__ selected,           // [topk]
    const int* __restrict__ count,              // [1]
    const unsigned int* __restrict__ positions,
    const int* __restrict__ block_table,
    const __nv_bfloat16* __restrict__ k_cache,  // [blocks, kv_block_size, row]
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ k_out,          // [topk * ratio + ratio - 1, row]
    __nv_bfloat16* __restrict__ v_out,
    int* __restrict__ tokens,                   // [1]
    const unsigned int kv_block_size,
    const unsigned int ratio,
    const unsigned int row,                     // elements per token (kv heads * head_dim)
    const unsigned int topk,
    const unsigned int selected_stride,
    const unsigned long long out_stride
) {
    selected += (size_t)blockIdx.y * selected_stride;
    count += blockIdx.y;
    positions += blockIdx.y;
    k_out += (size_t)blockIdx.y * out_stride;
    v_out += (size_t)blockIdx.y * out_stride;
    tokens += blockIdx.y;
    const unsigned int tid = threadIdx.x;
    const unsigned int pos = positions[0];
    const unsigned int n = (unsigned int)count[0];
    unsigned int src_tok, dst_row, num;
    if (blockIdx.x < topk) {
        if (blockIdx.x >= n) return;
        src_tok = (unsigned int)selected[blockIdx.x] * ratio;
        dst_row = blockIdx.x * ratio;
        num = ratio;
    } else {
        const unsigned int visible = (pos + 1) / ratio;
        src_tok = visible * ratio;
        dst_row = n * ratio;
        num = pos + 1 - src_tok;
        if (tid == 0) tokens[0] = (int)(dst_row + num);
    }
    for (unsigned int t = 0; t < num; ++t) {
        const unsigned int p = src_tok + t;
        const size_t src = ((size_t)block_table[p / kv_block_size] * kv_block_size + p % kv_block_size) * row;
        const size_t dst = (size_t)(dst_row + t) * row;
        for (unsigned int d = tid; d < row; d += QSA_BLOCK) {
            k_out[dst + d] = k_cache[src + d];
            v_out[dst + d] = v_cache[src + d];
        }
    }
}

// ── qsa_gather_nvfp4 ──
// qsa_gather for a layer whose K/V are stored as NVFP4: the selected tokens
// are dequantised into the BF16 scratch cache, so the attention kernel reads
// the values the cache holds. A block is a data section
// [kv_block_size, row / 2] (two FP4 E2M1 codes per byte, low nibble = even
// element) followed at `data_section_bytes` by the scales
// [kv_block_size, row / 16] (one FP8 E4M3 per 16 elements), as
// reshape_and_cache_flash_nvfp4 writes it:
//     value = e2m1(code) * e4m3(scale)
// Grid: (topk + 1, queries, 1)  Block: (256,1,1); per-query offsets as in
// qsa_gather.
extern "C" __global__ void qsa_gather_nvfp4(
    const int* __restrict__ selected,           // [topk]
    const int* __restrict__ count,              // [1]
    const unsigned int* __restrict__ positions,
    const int* __restrict__ block_table,
    const unsigned char* __restrict__ k_cache,  // [blocks, block_stride_bytes]
    const unsigned char* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ k_out,          // [topk * ratio + ratio - 1, row]
    __nv_bfloat16* __restrict__ v_out,
    int* __restrict__ tokens,                   // [1]
    const unsigned int kv_block_size,
    const unsigned int ratio,
    const unsigned int row,                     // elements per token (kv heads * head_dim)
    const unsigned int topk,
    const unsigned long long block_stride_bytes,
    const unsigned long long data_section_bytes,
    const unsigned int selected_stride,
    const unsigned long long out_stride
) {
    selected += (size_t)blockIdx.y * selected_stride;
    count += blockIdx.y;
    positions += blockIdx.y;
    k_out += (size_t)blockIdx.y * out_stride;
    v_out += (size_t)blockIdx.y * out_stride;
    tokens += blockIdx.y;
    const unsigned int tid = threadIdx.x;
    const unsigned int pos = positions[0];
    const unsigned int n = (unsigned int)count[0];
    unsigned int src_tok, dst_row, num;
    if (blockIdx.x < topk) {
        if (blockIdx.x >= n) return;
        src_tok = (unsigned int)selected[blockIdx.x] * ratio;
        dst_row = blockIdx.x * ratio;
        num = ratio;
    } else {
        const unsigned int visible = (pos + 1) / ratio;
        src_tok = visible * ratio;
        dst_row = n * ratio;
        num = pos + 1 - src_tok;
        if (tid == 0) tokens[0] = (int)(dst_row + num);
    }
    for (unsigned int t = 0; t < num; ++t) {
        const unsigned int p = src_tok + t;
        const size_t block = (size_t)block_table[p / kv_block_size] * block_stride_bytes;
        const size_t in_block = p % kv_block_size;
        const size_t data = block + in_block * (row / 2);
        const size_t scale = block + data_section_bytes + in_block * (row / 16);
        const size_t dst = (size_t)(dst_row + t) * row;
        for (unsigned int d = tid; d < row; d += QSA_BLOCK) {
            const unsigned int shift = 4 * (d & 1);
            const float kc = qsa_e2m1((k_cache[data + d / 2] >> shift) & 0xF);
            const float vc = qsa_e2m1((v_cache[data + d / 2] >> shift) & 0xF);
            k_out[dst + d] = __float2bfloat16(kc * qsa_e4m3(k_cache[scale + d / 16]));
            v_out[dst + d] = __float2bfloat16(vc * qsa_e4m3(v_cache[scale + d / 16]));
        }
    }
}
