#pragma once
#include "common.h"

// ============================================================================
// Vectorized Q4_K and Q6_K Dequantizers for Apple9 (Metal 4 MPP)
// ============================================================================

inline float2 unpack_q4k_scale_one(device const block_q4_K * xb, uint sb) {
    const float d    = float(xb->dm.x);
    const float dmin = float(xb->dm.y);
    device const uint8_t * sc = xb->scales;
    uint s, m;
    if (sb < 4) {
        s = sc[sb] & 63u;
        m = sc[sb + 4] & 63u;
    } else {
        s = (sc[sb + 4] & 0x0Fu) | ((sc[sb - 4] & 0xC0u) >> 2);
        m = (sc[sb + 4] >> 4)    | ((sc[sb]     & 0xC0u) >> 2);
    }
    return float2(d * float(s), dmin * float(m));
}

// Dequantize 16 bytes of Q4_K qs -> 32 halfs (16 low + 16 high) into dst_row[0..64].
// Zero redundant qs loads; 128-bit coalesced load!
inline void dequant_q4k_chunk16_to_sW64(
    device const block_q4_K * xb,
    uint pair,
    uint half_chunk,
    threadgroup half * dst_row
) {
    const float2 sm_lo = unpack_q4k_scale_one(xb, 2 * pair);
    const float2 sm_hi = unpack_q4k_scale_one(xb, 2 * pair + 1);
    const half dl_lo = half(sm_lo.x), ml_lo = half(sm_lo.y);
    const half dl_hi = half(sm_hi.x), ml_hi = half(sm_hi.y);

    const uint4 raw = *(device const uint4 *)(xb->qs + pair * 32 + half_chunk * 16);
    const uchar4 b0 = as_type<uchar4>(raw.x);
    const uchar4 b1 = as_type<uchar4>(raw.y);
    const uchar4 b2 = as_type<uchar4>(raw.z);
    const uchar4 b3 = as_type<uchar4>(raw.w);

    const uint off = half_chunk * 16;
    threadgroup half4 * dst_lo = (threadgroup half4 *)(dst_row + off);
    threadgroup half4 * dst_hi = (threadgroup half4 *)(dst_row + 32 + off);

    dst_lo[0] = fma(half4(b0 & 0x0F), dl_lo, -ml_lo);
    dst_lo[1] = fma(half4(b1 & 0x0F), dl_lo, -ml_lo);
    dst_lo[2] = fma(half4(b2 & 0x0F), dl_lo, -ml_lo);
    dst_lo[3] = fma(half4(b3 & 0x0F), dl_lo, -ml_lo);

    dst_hi[0] = fma(half4(b0 >> 4),   dl_hi, -ml_hi);
    dst_hi[1] = fma(half4(b1 >> 4),   dl_hi, -ml_hi);
    dst_hi[2] = fma(half4(b2 >> 4),   dl_hi, -ml_hi);
    dst_hi[3] = fma(half4(b3 >> 4),   dl_hi, -ml_hi);
}

// Fast fused-pair Q6_K dequantizer for BK=64:
// Loads `qh` ONCE for both sb=2*pair (q_id=0/2) and sb=2*pair+1 (q_id=1/3),
// and uses half4 FMA (2x Apple9 ALU throughput vs float4)!
inline void dequant_q6k_chunk16_to_sW64(
    device const block_q6_K * xb,
    uint pair,       // 0..3 -> half_id = pair >> 1, hi_nib = pair & 1
    uint sub,        // 0 (elems 0..15) or 1 (elems 16..31)
    threadgroup half * dst_row // stride 64 -> writes [sub*16..+16] and [32+sub*16..+16]
) {
    const uint half_id = pair >> 1;      // 0 or 1
    const uint hi_nib  = pair & 1;       // 0 -> q_id 0,1 (low nibble); 1 -> q_id 2,3 (high nibble)
    const uint sb0     = 2 * pair;
    const uint sb1     = sb0 + 1;
    const float d      = float(xb->d);
    const half dl0     = half(d * float(xb->scales[sb0 * 2 + sub]));
    const half ml0     = half(float(dl0) * 32.0f);
    const half dl1     = half(d * float(xb->scales[sb1 * 2 + sub]));
    const half ml1     = half(float(dl1) * 32.0f);

    device const packed_ushort4 * qh_p  = (device const packed_ushort4 *)(xb->qh + half_id * 32 + sub * 16);
    device const packed_ushort4 * ql0_p = (device const packed_ushort4 *)(xb->ql + half_id * 64 + sub * 16);
    device const packed_ushort4 * ql1_p = (device const packed_ushort4 *)(xb->ql + half_id * 64 + 32 + sub * 16);

    const uint shr_l  = hi_nib ? 4u : 0u;
    const uint shr_h0 = hi_nib ? 4u : 0u;
    const uint shr_h1 = hi_nib ? 6u : 2u;

    threadgroup half4 * out0 = (threadgroup half4 *)(dst_row + sub * 16);
    threadgroup half4 * out1 = (threadgroup half4 *)(dst_row + 32 + sub * 16);

    #pragma unroll
    for (uint c = 0; c < 2; ++c) {
        const ushort4 qh_u  = ushort4(qh_p[c]);
        const ushort4 ql0_u = ushort4(ql0_p[c]);
        const ushort4 ql1_u = ushort4(ql1_p[c]);

        const uchar4 qha = as_type<uchar4>(qh_u.xy);
        const uchar4 qhb = as_type<uchar4>(qh_u.zw);

        const uchar4 q0a = ((as_type<uchar4>(ql0_u.xy) >> shr_l) & 0x0F) | (((qha >> shr_h0) & 0x03) << 4);
        const uchar4 q0b = ((as_type<uchar4>(ql0_u.zw) >> shr_l) & 0x0F) | (((qhb >> shr_h0) & 0x03) << 4);
        out0[2 * c + 0] = fma(half4(q0a), dl0, -ml0);
        out0[2 * c + 1] = fma(half4(q0b), dl0, -ml0);

        const uchar4 q1a = ((as_type<uchar4>(ql1_u.xy) >> shr_l) & 0x0F) | (((qha >> shr_h1) & 0x03) << 4);
        const uchar4 q1b = ((as_type<uchar4>(ql1_u.zw) >> shr_l) & 0x0F) | (((qhb >> shr_h1) & 0x03) << 4);
        out1[2 * c + 0] = fma(half4(q1a), dl1, -ml1);
        out1[2 * c + 1] = fma(half4(q1b), dl1, -ml1);
    }
}

// Coalesced hardware cooperative tensor store (converts float -> half/bfloat in a
// matching cooperative tensor so cT_out.store(sY) emits vectorized hardware stores!)
template <typename OutT, typename AccT, typename MatmulT, typename TensorA, typename TensorB, typename CoopT>
inline void store_coop_fast(
    const thread MatmulT & mm,
    const thread CoopT & cT,
    device void * Y_raw,
    uint m_base, uint n_base,
    uint M, uint N, uint stride_y, uint out_col_off
) {
    auto tY = tensor<device OutT, dextents<int, 2>, tensor_inline>(
        (device OutT *)Y_raw + out_col_off, dextents<int, 2>((int)stride_y, (int)M)
    );
    auto sY = tY.slice((int)n_base, (int)m_base);
    if constexpr (is_same_v<AccT, OutT>) {
        cT.store(sY);
    } else {
        auto cOut = mm.template get_destination_cooperative_tensor<TensorA, TensorB, OutT>();
        #pragma unroll
        for (uint i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cOut[i] = OutT(cT[i]);
        }
        cOut.store(sY);
    }
}

// ============================================================================
// METAL 4.0 MPP Q4_K / Q6_K GEMM (BK=64 and BK=128, single & double-buffered)
// ============================================================================

template <int BM, int BN, int BK, int NSG, typename AccT>
kernel void gemm_quant_mpp_impl(
    device const void  * X_raw   [[buffer(0)]],
    device const void  * W_raw   [[buffer(1)]],
    device       void  * Y_raw   [[buffer(2)]],
    device const half  * LoraT   [[buffer(3)]],
    device const half  * LoraB   [[buffer(4)]],
    device const float * ModGate [[buffer(5)]],
    constant GemmParams & p      [[buffer(6)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint2 grid_dim [[threadgroups_per_grid]],
    uint  tid      [[thread_index_in_threadgroup]]
) {
    const uint2 tile = swizzle_tile_2d(tg_pos, grid_dim);
    const uint m_base = tile.x * BM;
    const uint n_base = tile.y * BN;
    if (m_base >= p.M || n_base >= p.N) return;

    threadgroup half sW[BN * BK];

    auto tX = tensor<device half, dextents<int, 2>, tensor_inline>(
        (device half *)X_raw, dextents<int, 2>((int)p.stride_x, (int)p.M)
    );
    auto tW = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(sW, extents<int, BK, BN>());

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<NSG>> mm;

    auto sX0 = tX.slice(0, (int)m_base);
    auto cT = mm.template get_destination_cooperative_tensor<decltype(sX0), decltype(tW), AccT>();
    #pragma unroll
    for (uint i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = AccT(0);
    }

    const uint num_sb = p.K / 256;
    constexpr uint NTHREADS = NSG * 32;
    constexpr uint PAIRS_PER_TILE = BK / 64; // 1 (BK=64) or 2 (BK=128)
    constexpr uint TILES_PER_SB   = 256 / BK;

    if (!FC_IS_Q6K) {
        device const block_q4_K * W_q4 = (device const block_q4_K *)W_raw;
        for (uint isb = 0; isb < num_sb; ++isb) {
            #pragma unroll
            for (uint t = 0; t < TILES_PER_SB; ++t) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = tid; idx < (uint)(BN * 2 * PAIRS_PER_TILE); idx += NTHREADS) {
                    const uint r  = idx / (2 * PAIRS_PER_TILE);
                    const uint rem = idx % (2 * PAIRS_PER_TILE);
                    const uint p_off = rem >> 1;
                    const uint hc    = rem & 1;
                    const uint pair  = t * PAIRS_PER_TILE + p_off;
                    const uint gn    = n_base + r;
                    threadgroup half * dst_row = sW + r * BK + p_off * 64;
                    if (gn < p.N) {
                        dequant_q4k_chunk16_to_sW64(W_q4 + (ulong)gn * num_sb + isb, pair, hc, dst_row);
                    } else {
                        threadgroup half4 * z0 = (threadgroup half4 *)(dst_row + hc * 16);
                        threadgroup half4 * z1 = (threadgroup half4 *)(dst_row + 32 + hc * 16);
                        z0[0] = 0.0h; z0[1] = 0.0h; z0[2] = 0.0h; z0[3] = 0.0h;
                        z1[0] = 0.0h; z1[1] = 0.0h; z1[2] = 0.0h; z1[3] = 0.0h;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto sX = tX.slice((int)(isb * 256 + t * BK), (int)m_base);
                mm.run(sX, tW, cT);
            }
        }
    } else {
        device const block_q6_K * W_q6 = (device const block_q6_K *)W_raw;
        for (uint isb = 0; isb < num_sb; ++isb) {
            #pragma unroll
            for (uint t = 0; t < TILES_PER_SB; ++t) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = tid; idx < (uint)(BN * 2 * PAIRS_PER_TILE); idx += NTHREADS) {
                    const uint r  = idx / (2 * PAIRS_PER_TILE);
                    const uint rem = idx % (2 * PAIRS_PER_TILE);
                    const uint p_off = rem >> 1;
                    const uint sub   = rem & 1;
                    const uint pair  = t * PAIRS_PER_TILE + p_off;
                    const uint gn    = n_base + r;
                    threadgroup half * dst_row = sW + r * BK + p_off * 64;
                    if (gn < p.N) {
                        dequant_q6k_chunk16_to_sW64(W_q6 + (ulong)gn * num_sb + isb, pair, sub, dst_row);
                    } else {
                        threadgroup half4 * z0 = (threadgroup half4 *)(dst_row + sub * 16);
                        threadgroup half4 * z1 = (threadgroup half4 *)(dst_row + 32 + sub * 16);
                        z0[0] = 0.0h; z0[1] = 0.0h; z0[2] = 0.0h; z0[3] = 0.0h;
                        z1[0] = 0.0h; z1[1] = 0.0h; z1[2] = 0.0h; z1[3] = 0.0h;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto sX = tX.slice((int)(isb * 256 + t * BK), (int)m_base);
                mm.run(sX, tW, cT);
            }
        }
    }

    // ---- Fused FP16 LoRA Epilogue directly onto cT (zero barriers, zero SRAM) ----
    if (FC_HAS_LORA) {
        const uint lt_stride = (p.stride_lt > 0) ? p.stride_lt : p.R;
        auto tLT = tensor<device half, dextents<int, 2>, tensor_inline>(
            (device half *)LoraT + p.lt_col_off, dextents<int, 2>((int)lt_stride, (int)p.M)
        );
        auto tLB = tensor<device half, dextents<int, 2>, tensor_inline>(
            (device half *)LoraB, dextents<int, 2>((int)p.R, (int)p.N)
        );
        constexpr auto lora_desc = matmul2d_descriptor(
            BM, BN, 32, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<lora_desc, execution_simdgroups<NSG>> mm_lora;
        for (uint r = 0; r < p.R; r += 32) {
            auto sLT = tLT.slice((int)r, (int)m_base);
            auto sLB = tLB.slice((int)r, (int)n_base);
            mm_lora.run(sLT, sLB, cT);
        }
    }

    if (FC_EPILOGUE_SILU) {
        #pragma unroll
        for (uint i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = AccT(fast_silu(float(cT[i])) * p.act_scale);
            }
        }
    } else if (p.act_scale != 1.0f) {
        #pragma unroll
        for (uint i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = AccT(float(cT[i]) * p.act_scale);
        }
    }

    if (FC_EPILOGUE_MUL) {
        // In-place multiply into Y (for SwiGLU pass 2: Y = silu(gate) * up)!
        if (FC_OUT_F16) {
            auto tY = tensor<device half, dextents<int, 2>, tensor_inline>(
                (device half *)Y_raw + p.out_col_off, dextents<int, 2>((int)p.stride_y, (int)p.M)
            );
            auto sY = tY.slice((int)n_base, (int)m_base);
            auto cY = mm.template get_destination_cooperative_tensor<decltype(sX0), decltype(tW), half>();
            cY.load(sY);
            #pragma unroll
            for (uint i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cY[i] = half(float(cY[i]) * float(cT[i]));
            }
            cY.store(sY);
        } else if (FC_OUT_BF16) {
            auto tY = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
                (device bfloat *)Y_raw + p.out_col_off, dextents<int, 2>((int)p.stride_y, (int)p.M)
            );
            auto sY = tY.slice((int)n_base, (int)m_base);
            auto cY = mm.template get_destination_cooperative_tensor<decltype(sX0), decltype(tW), bfloat>();
            cY.load(sY);
            #pragma unroll
            for (uint i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cY[i] = bfloat(float(cY[i]) * float(cT[i]));
            }
            cY.store(sY);
        } else {
            auto tY = tensor<device float, dextents<int, 2>, tensor_inline>(
                (device float *)Y_raw + p.out_col_off, dextents<int, 2>((int)p.stride_y, (int)p.M)
            );
            auto sY = tY.slice((int)n_base, (int)m_base);
            auto cY = mm.template get_destination_cooperative_tensor<decltype(sX0), decltype(tW), float>();
            cY.load(sY);
            #pragma unroll
            for (uint i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cY[i] *= float(cT[i]);
            }
            cY.store(sY);
        }
    } else if (FC_GATED_RES) {
        device float * Yf = (device float *)Y_raw;
        #pragma unroll
        for (uint i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint gn = n_base + (uint)idx[0];
                const uint gm = m_base + (uint)idx[1];
                if (gm < p.M && gn < p.N) {
                    const uint mod_row = (gm < p.prefix_len) ? 1u : 0u;
                    const float g = precise::tanh(ModGate[(ulong)mod_row * p.N + gn]);
                    Yf[(ulong)gm * p.stride_y + p.out_col_off + gn] += float(cT[i]) * g;
                }
            }
        }
    } else if (FC_OUT_F16) {
        store_coop_fast<half, AccT, decltype(mm), decltype(sX0), decltype(tW)>(
            mm, cT, Y_raw, m_base, n_base, p.M, p.N, p.stride_y, p.out_col_off
        );
    } else if (FC_OUT_BF16) {
        store_coop_fast<bfloat, AccT, decltype(mm), decltype(sX0), decltype(tW)>(
            mm, cT, Y_raw, m_base, n_base, p.M, p.N, p.stride_y, p.out_col_off
        );
    } else {
        store_coop_fast<float, AccT, decltype(mm), decltype(sX0), decltype(tW)>(
            mm, cT, Y_raw, m_base, n_base, p.M, p.N, p.stride_y, p.out_col_off
        );
    }
}

// Double-buffered BK=64 variant (1 barrier per 64K, overlaps dequant with MMA!)
template <int BM, int BN, int BK, int NSG, typename AccT>
kernel void gemm_quant_mpp_db_impl(
    device const void  * X_raw   [[buffer(0)]],
    device const void  * W_raw   [[buffer(1)]],
    device       void  * Y_raw   [[buffer(2)]],
    device const half  * LoraT   [[buffer(3)]],
    device const half  * LoraB   [[buffer(4)]],
    device const float * ModGate [[buffer(5)]],
    constant GemmParams & p      [[buffer(6)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint2 grid_dim [[threadgroups_per_grid]],
    uint  tid      [[thread_index_in_threadgroup]]
) {
    const uint2 tile = swizzle_tile_2d(tg_pos, grid_dim);
    const uint m_base = tile.x * BM;
    const uint n_base = tile.y * BN;
    if (m_base >= p.M || n_base >= p.N) return;

    threadgroup half sW[2][BN * BK];

    auto tX = tensor<device half, dextents<int, 2>, tensor_inline>(
        (device half *)X_raw, dextents<int, 2>((int)p.stride_x, (int)p.M)
    );
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(sW[0], extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(sW[1], extents<int, BK, BN>());

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<NSG>> mm;

    auto sX0 = tX.slice(0, (int)m_base);
    auto cT = mm.template get_destination_cooperative_tensor<decltype(sX0), decltype(tW0), AccT>();
    #pragma unroll
    for (uint i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = AccT(0);
    }

    const uint num_sb = p.K / 256;
    constexpr uint NTHREADS = NSG * 32;
    const uint total_tiles = num_sb * (256 / BK);

    auto load_tile = [&](uint t, threadgroup half * dst_buf) {
        const uint isb  = t >> 2; // BK == 64 -> 4 tiles per sb
        const uint pair = t & 3;
        for (uint idx = tid; idx < (uint)(BN * 2); idx += NTHREADS) {
            const uint r  = idx >> 1;
            const uint hc = idx & 1;
            const uint gn = n_base + r;
            threadgroup half * dst_row = dst_buf + r * 64;
            if (gn < p.N) {
                if (!FC_IS_Q6K) {
                    dequant_q4k_chunk16_to_sW64(
                        (device const block_q4_K *)W_raw + (ulong)gn * num_sb + isb,
                        pair, hc, dst_row
                    );
                } else {
                    dequant_q6k_chunk16_to_sW64(
                        (device const block_q6_K *)W_raw + (ulong)gn * num_sb + isb,
                        pair, hc, dst_row
                    );
                }
            } else {
                threadgroup half4 * z0 = (threadgroup half4 *)(dst_row + hc * 16);
                threadgroup half4 * z1 = (threadgroup half4 *)(dst_row + 32 + hc * 16);
                z0[0] = 0.0h; z0[1] = 0.0h; z0[2] = 0.0h; z0[3] = 0.0h;
                z1[0] = 0.0h; z1[1] = 0.0h; z1[2] = 0.0h; z1[3] = 0.0h;
            }
        }
    };

    load_tile(0, sW[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0; t < total_tiles; t += 2) {
        if (t + 1 < total_tiles) load_tile(t + 1, sW[1]);
        auto sXa = tX.slice((int)(t * BK), (int)m_base);
        mm.run(sXa, tW0, cT);
        if (t + 1 < total_tiles) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t + 2 < total_tiles) load_tile(t + 2, sW[0]);
            auto sXb = tX.slice((int)((t + 1) * BK), (int)m_base);
            mm.run(sXb, tW1, cT);
            if (t + 2 < total_tiles) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (FC_HAS_LORA) {
        const uint lt_stride = (p.stride_lt > 0) ? p.stride_lt : p.R;
        auto tLT = tensor<device half, dextents<int, 2>, tensor_inline>(
            (device half *)LoraT + p.lt_col_off, dextents<int, 2>((int)lt_stride, (int)p.M)
        );
        auto tLB = tensor<device half, dextents<int, 2>, tensor_inline>(
            (device half *)LoraB, dextents<int, 2>((int)p.R, (int)p.N)
        );
        constexpr auto lora_desc = matmul2d_descriptor(
            BM, BN, 32, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<lora_desc, execution_simdgroups<NSG>> mm_lora;
        for (uint r = 0; r < p.R; r += 32) {
            auto sLT = tLT.slice((int)r, (int)m_base);
            auto sLB = tLB.slice((int)r, (int)n_base);
            mm_lora.run(sLT, sLB, cT);
        }
    }

    if (FC_EPILOGUE_SILU) {
        #pragma unroll
        for (uint i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = AccT(fast_silu(float(cT[i])) * p.act_scale);
            }
        }
    } else if (p.act_scale != 1.0f) {
        #pragma unroll
        for (uint i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = AccT(float(cT[i]) * p.act_scale);
        }
    }

    if (FC_EPILOGUE_MUL) {
        if (FC_OUT_F16) {
            auto tY = tensor<device half, dextents<int, 2>, tensor_inline>(
                (device half *)Y_raw + p.out_col_off, dextents<int, 2>((int)p.stride_y, (int)p.M)
            );
            auto sY = tY.slice((int)n_base, (int)m_base);
            auto cY = mm.template get_destination_cooperative_tensor<decltype(sX0), decltype(tW0), half>();
            cY.load(sY);
            #pragma unroll
            for (uint i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cY[i] = half(float(cY[i]) * float(cT[i]));
            }
            cY.store(sY);
        } else if (FC_OUT_BF16) {
            auto tY = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
                (device bfloat *)Y_raw + p.out_col_off, dextents<int, 2>((int)p.stride_y, (int)p.M)
            );
            auto sY = tY.slice((int)n_base, (int)m_base);
            auto cY = mm.template get_destination_cooperative_tensor<decltype(sX0), decltype(tW0), bfloat>();
            cY.load(sY);
            #pragma unroll
            for (uint i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cY[i] = bfloat(float(cY[i]) * float(cT[i]));
            }
            cY.store(sY);
        } else {
            auto tY = tensor<device float, dextents<int, 2>, tensor_inline>(
                (device float *)Y_raw + p.out_col_off, dextents<int, 2>((int)p.stride_y, (int)p.M)
            );
            auto sY = tY.slice((int)n_base, (int)m_base);
            auto cY = mm.template get_destination_cooperative_tensor<decltype(sX0), decltype(tW0), float>();
            cY.load(sY);
            #pragma unroll
            for (uint i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cY[i] *= float(cT[i]);
            }
            cY.store(sY);
        }
    } else if (FC_GATED_RES) {
        device float * Yf = (device float *)Y_raw;
        #pragma unroll
        for (uint i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const uint gn = n_base + (uint)idx[0];
                const uint gm = m_base + (uint)idx[1];
                if (gm < p.M && gn < p.N) {
                    const uint mod_row = (gm < p.prefix_len) ? 1u : 0u;
                    const float g = precise::tanh(ModGate[(ulong)mod_row * p.N + gn]);
                    Yf[(ulong)gm * p.stride_y + p.out_col_off + gn] += float(cT[i]) * g;
                }
            }
        }
    } else if (FC_OUT_F16) {
        store_coop_fast<half, AccT, decltype(mm), decltype(sX0), decltype(tW0)>(
            mm, cT, Y_raw, m_base, n_base, p.M, p.N, p.stride_y, p.out_col_off
        );
    } else if (FC_OUT_BF16) {
        store_coop_fast<bfloat, AccT, decltype(mm), decltype(sX0), decltype(tW0)>(
            mm, cT, Y_raw, m_base, n_base, p.M, p.N, p.stride_y, p.out_col_off
        );
    } else {
        store_coop_fast<float, AccT, decltype(mm), decltype(sX0), decltype(tW0)>(
            mm, cT, Y_raw, m_base, n_base, p.M, p.N, p.stride_y, p.out_col_off
        );
    }
}

#define DECL_MPP_KERNEL(NAME, IMPL, BM, BN, BK, NSG, ACCT)                   \
template [[host_name(#NAME)]] kernel void IMPL<BM, BN, BK, NSG, ACCT>(       \
    device const void *, device const void *, device void *,                 \
    device const half *, device const half *, device const float *,          \
    constant GemmParams &, uint2, uint2, uint);

DECL_MPP_KERNEL(gemm_mpp_64x64_k64_4sg,    gemm_quant_mpp_impl,    64, 64,  64, 4, float)
DECL_MPP_KERNEL(gemm_mpp_64x64_k128_4sg,   gemm_quant_mpp_impl,    64, 64, 128, 4, float)
DECL_MPP_KERNEL(gemm_mpp_32x64_k128_4sg,   gemm_quant_mpp_impl,    32, 64, 128, 4, float)
DECL_MPP_KERNEL(gemm_mpp_64x64_k64_4sg_db, gemm_quant_mpp_db_impl, 64, 64,  64, 4, float)
DECL_MPP_KERNEL(gemm_mpp_64x64_k64_8sg,    gemm_quant_mpp_impl,    64, 64,  64, 8, float)
DECL_MPP_KERNEL(gemm_mpp_64x64_k128_8sg,   gemm_quant_mpp_impl,    64, 64, 128, 8, float)
