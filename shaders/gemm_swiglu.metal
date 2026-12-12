#pragma once
#include "common.h"
#include "gemm_quant.metal"

// ============================================================================
// KERNEL 2: 1-Pass In-SRAM Fused Gate + Up (Q4_K) + Fused LoRA + SwiGLU (M2)
// - BK=128, BM=64, BN=64, 4 simdgroups (128 threads)
// - Stores silu(gate) in `threadgroup half sGate[64*64]` (8 KB) + `sW[64*128]` (16 KB) -> 24 KB
//   Wait: at BK=64 (`sW` = 8 KB + `half sGate` = 8 KB = ONLY 16 KB!), OR `BK=128` (24 KB)!
//   We export BOTH k64 and k128 to benchmark head-to-head on M3 Pro!
// - Zero DRAM reads/writes for `gate` and `up` intermediate [M, 12288] tensors!
// ============================================================================

template <int BM, int BN, int BK, int NSG>
kernel void gemm_swiglu_mpp_impl(
    device const half       * X       [[buffer(0)]],
    device const block_q4_K * W_gate  [[buffer(1)]],
    device const block_q4_K * W_up    [[buffer(2)]],
    device       void       * Y_raw   [[buffer(3)]],
    device const half       * LoraTG  [[buffer(4)]],
    device const half       * LoraBG  [[buffer(5)]],
    device const half       * LoraTU  [[buffer(6)]],
    device const half       * LoraBU  [[buffer(7)]],
    constant SwigluGemmParams & p     [[buffer(8)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint2 grid_dim [[threadgroups_per_grid]],
    uint  tid      [[thread_index_in_threadgroup]]
) {
    const uint2 tile = swizzle_tile_2d(tg_pos, grid_dim);
    const uint m_base = tile.x * BM;
    const uint n_base = tile.y * BN;
    if (m_base >= p.M || n_base >= p.N) return;

    // Store silu(gate) in FP16 -> saves 8 KB threadgroup SRAM vs float!
    threadgroup half sW[BN * BK];
    threadgroup half sGate[BM * BN];

    auto tX = tensor<device half, dextents<int, 2>, tensor_inline>(
        (device half *)X, dextents<int, 2>((int)p.K, (int)p.M)
    );
    auto tW = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(
        sW, extents<int, BK, BN>()
    );

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<NSG>> mm;

    auto sX0 = tX.slice(0, (int)m_base);
    auto cAcc = mm.template get_destination_cooperative_tensor<decltype(sX0), decltype(tW), float>();

    const uint num_sb = p.K / 256;
    constexpr uint NTHREADS = NSG * 32;
    constexpr uint PAIRS_PER_TILE = BK / 64;
    constexpr uint TILES_PER_SB   = 256 / BK;

    // ---- PASS 1: Compute Gate = X @ W_gate^T (+ LoRA_gate) ----
    #pragma unroll
    for (uint i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
    }

    for (uint isb = 0; isb < num_sb; ++isb) {
        #pragma unroll
        for (uint t = 0; t < TILES_PER_SB; ++t) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < (uint)(BN * 2 * PAIRS_PER_TILE); idx += NTHREADS) {
                const uint r     = idx / (2 * PAIRS_PER_TILE);
                const uint rem   = idx % (2 * PAIRS_PER_TILE);
                const uint p_off = rem >> 1;
                const uint hc    = rem & 1;
                const uint pair  = t * PAIRS_PER_TILE + p_off;
                const uint gn    = n_base + r;
                threadgroup half * dst_row = sW + r * BK + p_off * 64;
                if (gn < p.N) {
                    dequant_q4k_chunk16_to_sW64(W_gate + (ulong)gn * num_sb + isb, pair, hc, dst_row);
                } else {
                    threadgroup half4 * z0 = (threadgroup half4 *)(dst_row + hc * 16);
                    threadgroup half4 * z1 = (threadgroup half4 *)(dst_row + 32 + hc * 16);
                    z0[0] = 0.0h; z0[1] = 0.0h; z0[2] = 0.0h; z0[3] = 0.0h;
                    z1[0] = 0.0h; z1[1] = 0.0h; z1[2] = 0.0h; z1[3] = 0.0h;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto sX = tX.slice((int)(isb * 256 + t * BK), (int)m_base);
            mm.run(sX, tW, cAcc);
        }
    }

    if (FC_HAS_LORA) {
        const uint lt_sg = (p.stride_lt_g > 0) ? p.stride_lt_g : p.R;
        auto tLT = tensor<device half, dextents<int, 2>, tensor_inline>(
            (device half *)LoraTG + p.lt_col_off_g, dextents<int, 2>((int)lt_sg, (int)p.M)
        );
        auto tLB = tensor<device half, dextents<int, 2>, tensor_inline>(
            (device half *)LoraBG, dextents<int, 2>((int)p.R, (int)p.N)
        );
        constexpr auto lora_desc = matmul2d_descriptor(
            BM, BN, 32, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<lora_desc, execution_simdgroups<NSG>> mm_lora;
        for (uint r = 0; r < p.R; r += 32) {
            auto sLT = tLT.slice((int)r, (int)m_base);
            auto sLB = tLB.slice((int)r, (int)n_base);
            mm_lora.run(sLT, sLB, cAcc);
        }
    }

    auto tGate = tensor<threadgroup half, extents<int, BN, BM>, tensor_inline>(
        sGate, extents<int, BN, BM>()
    );
    {
        auto cGateH = mm.template get_destination_cooperative_tensor<decltype(sX0), decltype(tW), half>();
        #pragma unroll
        for (uint i = 0; i < cAcc.get_capacity(); ++i) {
            if (cAcc.is_valid_element(i)) cGateH[i] = half(fast_silu(cAcc[i]));
        }
        cGateH.store(tGate);
    }

    // ---- PASS 2: Compute Up = X @ W_up^T (+ LoRA_up) ----
    #pragma unroll
    for (uint i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f;
    }

    device const block_q4_K * W_up_ptr = FC_FUSED_GATE_UP
        ? (W_gate + (ulong)p.N * num_sb)
        : W_up;

    for (uint isb = 0; isb < num_sb; ++isb) {
        #pragma unroll
        for (uint t = 0; t < TILES_PER_SB; ++t) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < (uint)(BN * 2 * PAIRS_PER_TILE); idx += NTHREADS) {
                const uint r     = idx / (2 * PAIRS_PER_TILE);
                const uint rem   = idx % (2 * PAIRS_PER_TILE);
                const uint p_off = rem >> 1;
                const uint hc    = rem & 1;
                const uint pair  = t * PAIRS_PER_TILE + p_off;
                const uint gn    = n_base + r;
                threadgroup half * dst_row = sW + r * BK + p_off * 64;
                if (gn < p.N) {
                    dequant_q4k_chunk16_to_sW64(W_up_ptr + (ulong)gn * num_sb + isb, pair, hc, dst_row);
                } else {
                    threadgroup half4 * z0 = (threadgroup half4 *)(dst_row + hc * 16);
                    threadgroup half4 * z1 = (threadgroup half4 *)(dst_row + 32 + hc * 16);
                    z0[0] = 0.0h; z0[1] = 0.0h; z0[2] = 0.0h; z0[3] = 0.0h;
                    z1[0] = 0.0h; z1[1] = 0.0h; z1[2] = 0.0h; z1[3] = 0.0h;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto sX = tX.slice((int)(isb * 256 + t * BK), (int)m_base);
            mm.run(sX, tW, cAcc);
        }
    }

    if (FC_HAS_LORA) {
        const uint lt_su = (p.stride_lt_u > 0) ? p.stride_lt_u : p.R;
        auto tLT = tensor<device half, dextents<int, 2>, tensor_inline>(
            (device half *)LoraTU + p.lt_col_off_u, dextents<int, 2>((int)lt_su, (int)p.M)
        );
        auto tLB = tensor<device half, dextents<int, 2>, tensor_inline>(
            (device half *)LoraBU, dextents<int, 2>((int)p.R, (int)p.N)
        );
        constexpr auto lora_desc = matmul2d_descriptor(
            BM, BN, 32, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<lora_desc, execution_simdgroups<NSG>> mm_lora;
        for (uint r = 0; r < p.R; r += 32) {
            auto sLT = tLT.slice((int)r, (int)m_base);
            auto sLB = tLB.slice((int)r, (int)n_base);
            mm_lora.run(sLT, sLB, cAcc);
        }
    }

    // ---- Fuse silu(gate) * up * out_scale in registers and hardware-store! ----
    auto cGateH = mm.template get_destination_cooperative_tensor<decltype(sX0), decltype(tW), half>();
    cGateH.load(tGate);
    #pragma unroll
    for (uint i = 0; i < cAcc.get_capacity(); ++i) {
        if (cAcc.is_valid_element(i)) {
            cAcc[i] = float(cGateH[i]) * cAcc[i] * p.out_scale;
        }
    }

    if (FC_OUT_F16) {
        store_coop_fast<half, float, decltype(mm), decltype(sX0), decltype(tW)>(
            mm, cAcc, Y_raw, m_base, n_base, p.M, p.N, p.N, 0
        );
    } else if (FC_OUT_BF16) {
        store_coop_fast<bfloat, float, decltype(mm), decltype(sX0), decltype(tW)>(
            mm, cAcc, Y_raw, m_base, n_base, p.M, p.N, p.N, 0
        );
    } else {
        store_coop_fast<float, float, decltype(mm), decltype(sX0), decltype(tW)>(
            mm, cAcc, Y_raw, m_base, n_base, p.M, p.N, p.N, 0
        );
    }
}

template [[host_name("gemm_swiglu_mpp_64x64_k64_4sg")]]
kernel void gemm_swiglu_mpp_impl<64, 64, 64, 4>(
    device const half *, device const block_q4_K *, device const block_q4_K *,
    device void *, device const half *, device const half *,
    device const half *, device const half *,
    constant SwigluGemmParams &, uint2, uint2, uint);

template [[host_name("gemm_swiglu_mpp_64x64_k128_4sg")]]
kernel void gemm_swiglu_mpp_impl<64, 64, 128, 4>(
    device const half *, device const block_q4_K *, device const block_q4_K *,
    device void *, device const half *, device const half *,
    device const half *, device const half *,
    constant SwigluGemmParams &, uint2, uint2, uint);
