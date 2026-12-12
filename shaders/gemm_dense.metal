#pragma once
#include "common.h"

// ============================================================================
// KERNEL 3: Metal 4 MPP Dense GEMM (FP16 & BF16)
// Used for:
//   - Batched LoRA-down projections: h [M, K] @ A_packed [R_total, K]^T -> T [M, R_total] (FP16)
//   - Prelude / Postlude BF16 linears (img_in, txt_in, modulation.1, norm_out, proj_out, time_embed)
// ============================================================================

// FP16 X[M, K] @ FP16 W[N, K]^T -> FP16 Y[M, N] (e.g. batched lora_down N=64, 128, 192!)
template <int BM, int BN, int BK, int NSG>
kernel void gemm_dense_f16_impl(
    device const half * X [[buffer(0)]],
    device const half * W [[buffer(1)]],
    device       half * Y [[buffer(2)]],
    constant GemmParams & p [[buffer(3)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint2 grid_dim [[threadgroups_per_grid]]
) {
    const uint2 tile = swizzle_tile_2d(tg_pos, grid_dim);
    const uint m_base = tile.x * BM;
    const uint n_base = tile.y * BN;
    if (m_base >= p.M || n_base >= p.N) return;

    auto tX = tensor<device half, dextents<int, 2>, tensor_inline>(
        (device half *)X, dextents<int, 2>((int)p.stride_x, (int)p.M)
    );
    auto tW = tensor<device half, dextents<int, 2>, tensor_inline>(
        (device half *)W, dextents<int, 2>((int)p.K, (int)p.N)
    );

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<NSG>> mm;

    auto sX0 = tX.slice(0, (int)m_base);
    auto sW0 = tW.slice(0, (int)n_base);
    auto cT = mm.template get_destination_cooperative_tensor<decltype(sX0), decltype(sW0), float>();
    #pragma unroll
    for (uint i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint k = 0; k < p.K; k += BK) {
        auto sX = tX.slice((int)k, (int)m_base);
        auto sW = tW.slice((int)k, (int)n_base);
        mm.run(sX, sW, cT);
    }

    auto cH = mm.template get_destination_cooperative_tensor<decltype(sX0), decltype(sW0), half>();
    #pragma unroll
    for (uint i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cH[i] = half(cT[i] * p.act_scale);
    }
    auto tY = tensor<device half, dextents<int, 2>, tensor_inline>(
        Y + p.out_col_off, dextents<int, 2>((int)p.stride_y, (int)p.M)
    );
    auto sY = tY.slice((int)n_base, (int)m_base);
    cH.store(sY);
}

template [[host_name("gemm_dense_f16_64x64_k64_4sg")]]
kernel void gemm_dense_f16_impl<64, 64, 64, 4>(
    device const half *, device const half *, device half *,
    constant GemmParams &, uint2, uint2);

// General F32 X[M, K] @ BF16 W[N, K]^T -> F32 Y[M, N]
// Also warp-parallel BF16 GEMV for skinny matrices (M <= 16, K = 4096):
//   1 simdgroup (32 threads) per (m, n) output, grid = (N, M), tg = (32, 1) -> <0.05 ms!
kernel void gemm_f32_bf16w(
    device const float  * X [[buffer(0)]],
    device const bfloat * W [[buffer(1)]],
    device       float  * Y [[buffer(2)]],
    constant GemmParams & p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint n = gid.x;
    const uint m = gid.y;
    if (m >= p.M || n >= p.N) return;

    device const float  * xp = X + (ulong)m * p.stride_x;
    device const bfloat * wp = W + (ulong)n * p.K;

    float4 acc = 0.0f;
    uint k = 0;
    for (; k + 4 <= p.K; k += 4) {
        float4 xv = *(device const float4 *)(xp + k);
        float4 wv = float4(*(device const bfloat4 *)(wp + k));
        acc = fma(xv, wv, acc);
    }
    float sum = acc.x + acc.y + acc.z + acc.w;
    for (; k < p.K; ++k) {
        sum = fma(xp[k], float(wp[k]), sum);
    }
    Y[(ulong)m * p.stride_y + p.out_col_off + n] = sum * p.act_scale;
}

// Fast 4-simdgroup BF16 GEMV for skinny M (timestep_embed, modulation.1, norm_out.linear):
// Each simdgroup (32 lanes) computes 1 output column n for row m.
// Grid = (N.div_ceil(4), M), tg = 128 threads.
kernel void gemv_f32_bf16w(
    device const float  * X [[buffer(0)]],
    device const bfloat * W [[buffer(1)]],
    device       float  * Y [[buffer(2)]],
    constant GemmParams & p [[buffer(3)]],
    uint2 tg_pos  [[threadgroup_position_in_grid]],
    uint  sg_id   [[simdgroup_index_in_threadgroup]],
    uint  lane_id [[thread_index_in_simdgroup]]
) {
    const uint m = tg_pos.y;
    const uint n = tg_pos.x * 4u + sg_id;
    if (m >= p.M || n >= p.N) return;

    device const float  * xp = X + (ulong)m * p.stride_x;
    device const bfloat * wp = W + (ulong)n * p.K;

    float4 acc = 0.0f;
    for (uint k = lane_id * 4u; k + 4u <= p.K; k += 128u) {
        acc = fma(*(device const float4 *)(xp + k), float4(*(device const bfloat4 *)(wp + k)), acc);
    }
    float sum = simd_sum(acc.x + acc.y + acc.z + acc.w);
    if ((p.K & 3u) != 0u && lane_id == 0u) {
        for (uint k = p.K & ~3u; k < p.K; ++k) sum = fma(xp[k], float(wp[k]), sum);
    }
    if (lane_id == 0u) {
        Y[(ulong)m * p.stride_y + p.out_col_off + n] = sum * p.act_scale;
    }
}

// Fast Metal 4 MPP BF16 X[M, K] @ BF16 W[N, K]^T -> F32 Y[M, N] for larger BF16 projections
// (e.g. img_in [4096, 64 -> 4096], proj_out [4096, 4096 -> 64], txt_in [T_txt, 4096 -> 4096])
template <int BM, int BN, int BK, int NSG>
kernel void gemm_dense_bf16_f32_impl(
    device const float  * X_f32 [[buffer(0)]],
    device const bfloat * W_bf  [[buffer(1)]],
    device       float  * Y_f32 [[buffer(2)]],
    constant GemmParams & p     [[buffer(3)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint2 grid_dim [[threadgroups_per_grid]],
    uint  tid      [[thread_index_in_threadgroup]]
) {
    const uint2 tile = swizzle_tile_2d(tg_pos, grid_dim);
    const uint m_base = tile.x * BM;
    const uint n_base = tile.y * BN;
    if (m_base >= p.M || n_base >= p.N) return;

    threadgroup bfloat sX[BM * BK];
    auto tX = tensor<threadgroup bfloat, extents<int, BK, BM>, tensor_inline>(sX, extents<int, BK, BM>());
    auto tW = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        (device bfloat *)W_bf, dextents<int, 2>((int)p.K, (int)p.N)
    );

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<NSG>> mm;

    auto sW0 = tW.slice(0, (int)n_base);
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(sW0), float>();
    #pragma unroll
    for (uint i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    constexpr uint NTHREADS = NSG * 32;
    for (uint k = 0; k < p.K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < (uint)(BM * BK / 4); idx += NTHREADS) {
            const uint r = (idx * 4) / BK;
            const uint c = (idx * 4) % BK;
            const uint gm = m_base + r;
            const uint gk = k + c;
            threadgroup bfloat4 * dst = (threadgroup bfloat4 *)(sX + r * BK + c);
            if (gm < p.M && gk + 4 <= p.K) {
                *dst = bfloat4(*(device const float4 *)(X_f32 + (ulong)gm * p.stride_x + gk));
            } else {
                *dst = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sW = tW.slice((int)k, (int)n_base);
        mm.run(tX, sW, cT);
    }

    auto tY = tensor<device float, dextents<int, 2>, tensor_inline>(
        Y_f32 + p.out_col_off, dextents<int, 2>((int)p.stride_y, (int)p.M)
    );
    auto sY = tY.slice((int)n_base, (int)m_base);
    cT.store(sY);
}

template [[host_name("gemm_dense_bf16_64x64_k64_4sg")]]
kernel void gemm_dense_bf16_f32_impl<64, 64, 64, 4>(
    device const float *, device const bfloat *, device float *,
    constant GemmParams &, uint2, uint2, uint);
