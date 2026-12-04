// SPDX-License-Identifier: AGPL-3.0-only

// Inputs of the MTP (draft) head of the qwen4_exp family.
//
// A draft pair = (residual streams of the target at position p, embedding of
// the token at p + 1). The head computes, per pair t:
//   e          = fc_embedding(rmsnorm(embedding[t]))          [H]
//   s[i]       = fc_hidden(rmsnorm(streams[t])[i])            [hc, H]
//   streams'[i] = s[i] + e                                      FP32
// Both norms are Gemma-style RMS norms (weight 1 + w) with ONE RMS over the
// whole row: H values for the embedding, hc * H for the streams (reference:
// vLLM `fused_pre_fc_norms_split`, reduction over the full row). The two
// projections run as GEMMs between these kernels.

#include <cuda_bf16.h>

#define MTP_BLOCK 256

__device__ __forceinline__ float mtp_block_sum(float* red, unsigned int tid, float v) {
    red[tid] = v;
    __syncthreads();
    for (unsigned int s = MTP_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const float total = red[0];
    __syncthreads();
    return total;
}

// out[t, :] = x[t, :] * rsqrt(mean(x[t]^2) + eps) * (1 + w), row width W.
// Grid: (T,1,1)  Block: (256,1,1).
extern "C" __global__ void mtp_norm_f32(
    const float* __restrict__ x,       // [T, W]
    const float* __restrict__ w,       // [W]
    __nv_bfloat16* __restrict__ out,   // [T, W]
    const unsigned int width,
    const float eps
) {
    __shared__ float red[MTP_BLOCK];
    const unsigned int tid = threadIdx.x;
    const float* row = x + (size_t)blockIdx.x * width;
    __nv_bfloat16* o = out + (size_t)blockIdx.x * width;
    float acc = 0.0f;
    for (unsigned int d = tid; d < width; d += MTP_BLOCK) acc += row[d] * row[d];
    const float rs = rsqrtf(mtp_block_sum(red, tid, acc) / (float)width + eps);
    for (unsigned int d = tid; d < width; d += MTP_BLOCK) {
        o[d] = __float2bfloat16(row[d] * rs * (1.0f + w[d]));
    }
}

// The same for a BF16 input row (the token embeddings).
extern "C" __global__ void mtp_norm_bf16(
    const __nv_bfloat16* __restrict__ x, // [T, W]
    const float* __restrict__ w,         // [W]
    __nv_bfloat16* __restrict__ out,     // [T, W]
    const unsigned int width,
    const float eps
) {
    __shared__ float red[MTP_BLOCK];
    const unsigned int tid = threadIdx.x;
    const __nv_bfloat16* row = x + (size_t)blockIdx.x * width;
    __nv_bfloat16* o = out + (size_t)blockIdx.x * width;
    float acc = 0.0f;
    for (unsigned int d = tid; d < width; d += MTP_BLOCK) {
        const float v = __bfloat162float(row[d]);
        acc += v * v;
    }
    const float rs = rsqrtf(mtp_block_sum(red, tid, acc) / (float)width + eps);
    for (unsigned int d = tid; d < width; d += MTP_BLOCK) {
        o[d] = __float2bfloat16(__bfloat162float(row[d]) * rs * (1.0f + w[d]));
    }
}

// streams[t, i, d] = s[t * hc + i, d] + e[t, d].
// Grid: (ceil(H / 256), T, 1)  Block: (256,1,1).
extern "C" __global__ void mtp_combine(
    const __nv_bfloat16* __restrict__ s, // [T * hc, H]
    const __nv_bfloat16* __restrict__ e, // [T, H]
    float* __restrict__ streams,         // [T, hc, H]
    const unsigned int hidden_size,
    const unsigned int hc
) {
    const unsigned int d = blockIdx.x * MTP_BLOCK + threadIdx.x;
    if (d >= hidden_size) return;
    const size_t t = blockIdx.y;
    const float ev = __bfloat162float(e[t * hidden_size + d]);
    for (unsigned int i = 0; i < hc; ++i) {
        const size_t at = (t * hc + i) * hidden_size + d;
        streams[at] = __bfloat162float(s[at]) + ev;
    }
}
