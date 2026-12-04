// SPDX-License-Identifier: AGPL-3.0-only

// Few-row kernels of the qwen4_exp family (speculative verify: the last
// token plus up to three drafts). A prefill chunk of 1-4 tokens ran its
// projections through the tiled prefill GEMM, built for 64-row tiles: at
// that size it cost about four decode steps. These kernels read every
// weight row once, like the decode GEMVs, and form one dot product per
// activation row.
//
//   dense_gemv_bf16_rows[_f32out]  C[m, n] = sum_k A[m, k] * B[n, k], m < M <= 4
//   moe_gate_up_rows              NVFP4 expert gate/up projections, one slot
//                                 per (token, routed expert); slot s reads
//                                 activation row s / top_k

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define ROWS_MAX 4

// ── Dense BF16 GEMV over up to four activation rows ──
//
// Two outputs per block, 128 threads (4 warps) reduce K for each. 128-bit
// loads: 8 BF16 per load. K must be a multiple of 8 (all model dims are).
#define DR_BLOCK 256
#define DR_OUTS 2
#define DR_TPO (DR_BLOCK / DR_OUTS)
#define DR_WARPS (DR_TPO / 32)

__device__ __forceinline__ void dr_fma8(const uint4 w, const uint4 a, float& acc) {
    const unsigned int wr[4] = {w.x, w.y, w.z, w.w};
    const unsigned int ar[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float w_lo = __uint_as_float(wr[i] << 16);
        const float w_hi = __uint_as_float(wr[i] & 0xFFFF0000u);
        const float a_lo = __uint_as_float(ar[i] << 16);
        const float a_hi = __uint_as_float(ar[i] & 0xFFFF0000u);
        acc += a_lo * w_lo + a_hi * w_hi;
    }
}

// Sums of row `m` for this block's outputs, reduced across the warps of an
// output; written by lane 0 of the output's first warp.
template <bool F32OUT>
__device__ __forceinline__ void dr_gemv(
    const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B, void* __restrict__ C,
    unsigned int N, unsigned int K, unsigned int M
) {
    __shared__ float red[ROWS_MAX][DR_OUTS][DR_WARPS];
    const unsigned int out = threadIdx.x / DR_TPO;
    const unsigned int t = threadIdx.x % DR_TPO;
    const unsigned int n = blockIdx.x * DR_OUTS + out;
    const unsigned int kv = K / 8;
    float acc[ROWS_MAX] = {0.f, 0.f, 0.f, 0.f};
    if (n < N) {
        const uint4* w = (const uint4*)(B + (size_t)n * K);
        for (unsigned int i = t; i < kv; i += DR_TPO) {
            const uint4 wv = w[i];
#pragma unroll
            for (unsigned int m = 0; m < ROWS_MAX; ++m) {
                if (m < M) dr_fma8(wv, ((const uint4*)(A + (size_t)m * K))[i], acc[m]);
            }
        }
    }
#pragma unroll
    for (unsigned int m = 0; m < ROWS_MAX; ++m) {
        float v = acc[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
        if ((t & 31) == 0) red[m][out][t / 32] = v;
    }
    __syncthreads();
    if (t == 0 && n < N) {
        for (unsigned int m = 0; m < M; ++m) {
            float s = 0.f;
#pragma unroll
            for (unsigned int w = 0; w < DR_WARPS; ++w) s += red[m][out][w];
            if (F32OUT) {
                ((float*)C)[(size_t)m * N + n] = s;
            } else {
                ((__nv_bfloat16*)C)[(size_t)m * N + n] = __float2bfloat16(s);
            }
        }
    }
}

// Grid: (ceil(N / 2), 1, 1)  Block: (256, 1, 1)
extern "C" __global__ void dense_gemv_bf16_rows(
    const __nv_bfloat16* __restrict__ A, // [M, K]
    const __nv_bfloat16* __restrict__ B, // [N, K]
    __nv_bfloat16* __restrict__ C,       // [M, N]
    unsigned int N, unsigned int K, unsigned int M
) {
    dr_gemv<false>(A, B, C, N, K, M);
}

// The same with FP32 output (router logits).
extern "C" __global__ void dense_gemv_bf16_rows_f32out(
    const __nv_bfloat16* __restrict__ A, // [M, K]
    const __nv_bfloat16* __restrict__ B, // [N, K]
    float* __restrict__ C,               // [M, N]
    unsigned int N, unsigned int K, unsigned int M
) {
    dr_gemv<true>(A, B, C, N, K, M);
}

// ── NVFP4 expert gate/up, one slot per (token, routed expert) ──
//
// As moe_expert_gemv_gate_up (moe_expert_gemv_fused.cu), but slot s reads
// activation row s / top_k. blockIdx.z selects gate (0) or up (1).
// Grid: (ceil(N / 4), slots, 2)  Block: (128, 1, 1)
#define GU_BLOCK 128
#define GU_OUTS 4
#define GU_GROUP 16

__device__ __constant__ float GU_E2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float gu_e4m3(unsigned char b) {
    __nv_fp8_e4m3 f;
    *(unsigned char*)&f = b;
    return (float)f;
}

extern "C" __global__ void moe_gate_up_rows(
    const __nv_bfloat16* __restrict__ A,                     // [tokens, K]
    const unsigned long long* __restrict__ gate_packed_ptrs, // [E]
    const unsigned long long* __restrict__ gate_scale_ptrs,  // [E]
    const float* __restrict__ gate_scale2,                   // [E]
    __nv_bfloat16* __restrict__ gate_out,                    // [slots, N]
    const unsigned long long* __restrict__ up_packed_ptrs,   // [E]
    const unsigned long long* __restrict__ up_scale_ptrs,    // [E]
    const float* __restrict__ up_scale2,                     // [E]
    __nv_bfloat16* __restrict__ up_out,                      // [slots, N]
    const unsigned int* __restrict__ expert_ids,             // [slots]
    unsigned int N, unsigned int K, unsigned int top_k
) {
    const unsigned int slot = blockIdx.y;
    const unsigned int e = expert_ids[slot];
    const bool up = blockIdx.z == 1;
    const unsigned char* bp = (const unsigned char*)(up ? up_packed_ptrs[e] : gate_packed_ptrs[e]);
    const unsigned char* bs = (const unsigned char*)(up ? up_scale_ptrs[e] : gate_scale_ptrs[e]);
    const float s2 = up ? up_scale2[e] : gate_scale2[e];
    __nv_bfloat16* C = up ? up_out : gate_out;
    const __nv_bfloat16* a = A + (size_t)(slot / top_k) * K;

    __shared__ float lut[16];
    if (threadIdx.x < 16) lut[threadIdx.x] = GU_E2M1[threadIdx.x];
    __syncthreads();

    const unsigned int tpo = GU_BLOCK / GU_OUTS; // one warp per output
    const unsigned int lane = threadIdx.x % tpo;
    const unsigned int n = blockIdx.x * GU_OUTS + threadIdx.x / tpo;
    if (n >= N) return;
    const unsigned int groups = K / GU_GROUP;
    float acc = 0.f;
    for (unsigned int k8 = lane; k8 < K / 8; k8 += tpo) {
        const uint4 av = ((const uint4*)a)[k8];
        const unsigned int ar[4] = {av.x, av.y, av.z, av.w};
        const unsigned int packed = *(const unsigned int*)(bp + (size_t)n * (K / 2) + k8 * 4);
        const float scale = gu_e4m3(bs[(size_t)n * groups + (k8 * 8) / GU_GROUP]) * s2;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const unsigned int byte = (packed >> (b * 8)) & 0xFF;
            acc += __uint_as_float(ar[b] << 16) * (lut[byte & 0xF] * scale);
            acc += __uint_as_float(ar[b] & 0xFFFF0000u) * (lut[byte >> 4] * scale);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, o);
    if (lane == 0) C[(size_t)slot * N + n] = __float2bfloat16(acc);
}
