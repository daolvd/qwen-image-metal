#pragma once
#include "common.h"

// ============================================================================
// KERNEL 4: Apple9 Metal 4 MPP FlashAttention D=128 (v2 — Zero vals[] Regs!)
// Sweeps BM/BN tile shapes (64x32 = 12 KB SRAM, 32x64 = 12 KB SRAM, 64x64 = 24 KB SRAM)
// Eliminates the 32-register float vals[32] array by 2-pass SRAM reads (1-cycle latency)!
// Supports dual-buffer zero-copy Prefix KV, zero-buffer causal mask, lazy O rescale,
// and lossless P@V tile skip (FC_SKIP_PV).
// ============================================================================

template <int BM, int BN, int NSG>
kernel void qwen_flash_attn_128_mpp_impl(
    device const half * Q_all    [[buffer(0)]],
    device const half * K_pref   [[buffer(1)]],
    device const half * V_pref   [[buffer(2)]],
    device const half * K_img    [[buffer(3)]],
    device const half * V_img    [[buffer(4)]],
    device       void * O_raw    [[buffer(5)]],
    constant FlashAttnParams & p [[buffer(6)]],
    uint2 tg_pos   [[threadgroup_position_in_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint  lane_id  [[thread_index_in_simdgroup]]
) {
    constexpr int D = 128;
    constexpr int NTHREADS = NSG * 32;
    constexpr int THREADS_PER_ROW = NTHREADS / BM; // e.g. 128/64=2, 128/32=4
    constexpr int COLS_PER_THREAD = BN / THREADS_PER_ROW; // e.g. 32/2=16, 64/4=16, 64/2=32
    constexpr float LOG2E = 1.4426950408889634f;

    const uint q_base = tg_pos.x * BM;
    const uint head   = tg_pos.y;
    if (q_base >= p.Q_len || head >= p.num_heads) return;

    // 12 KB total for 64x32 or 32x64!
    threadgroup float sS[BM * BN];
    threadgroup half  sP[BM * BN];
    threadgroup float sAlpha[BM];
    threadgroup float sInvL[BM];
    threadgroup uint  sSgFlags[NSG]; // per-simdgroup: bit 0 = any_rescale, bit 1 = any_active

    const ulong q_head_stride  = (ulong)(p.q_stride_tokens > 0 ? p.q_stride_tokens : p.Q_len) * D;
    const uint img_kv_len      = FC_HAS_PREFIX ? (p.KV_len - p.prefix_len) : p.KV_len;
    const ulong kv_head_stride = (ulong)(p.kv_stride_tokens > 0 ? p.kv_stride_tokens : img_kv_len) * D;

    device const half * Q_head  = Q_all  + (ulong)head * q_head_stride + (ulong)p.q_row_offset * D;
    device const half * Kp_head = K_pref + (ulong)head * (ulong)p.prefix_len * D;
    device const half * Vp_head = V_pref + (ulong)head * (ulong)p.prefix_len * D;
    device const half * Ki_head = K_img  + (ulong)head * kv_head_stride;
    device const half * Vi_head = V_img  + (ulong)head * kv_head_stride;

    auto tQ = tensor<device half, dextents<int, 2>, tensor_inline>(
        (device half *)Q_head, dextents<int, 2>(D, (int)p.Q_len)
    );
    auto sQ = tQ.slice(0, (int)q_base);

    auto tS = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(
        sS, extents<int, BN, BM>()
    );
    auto tP = tensor<threadgroup half, extents<int, BN, BM>, tensor_inline>(
        sP, extents<int, BN, BM>()
    );

    constexpr auto desc_qk = matmul2d_descriptor(
        BM, BN, D, false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        BM, D, BN, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<NSG>> mm_qk;
    matmul2d<desc_pv, execution_simdgroups<NSG>> mm_pv;

    auto tV_dummy = tensor<device half, dextents<int, 2>, tensor_inline>(
        (device half *)Vi_head, dextents<int, 2>(D, max((int)img_kv_len, 1))
    );
    auto sV_dummy = tV_dummy.slice(0, 0);
    auto cO = mm_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(sV_dummy), float>();
    #pragma unroll
    for (uint i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    const uint sm_row  = tid / THREADS_PER_ROW;
    const uint sm_sub  = tid % THREADS_PER_ROW;
    const uint sm_col0 = sm_sub * COLS_PER_THREAD;
    const float scale_log2 = p.scale * LOG2E;
    const float skip_thresh_log2 = p.skip_threshold * LOG2E;

    float m_row = -INFINITY;
    float l_row = 0.0f;

    auto process_kv_range = [&](device const half * K_ptr,
                                device const half * V_ptr,
                                uint range_len,
                                uint kv_global_base) {
        if (range_len == 0) return;

        auto tK = tensor<device half, dextents<int, 2>, tensor_inline>(
            (device half *)K_ptr, dextents<int, 2>(D, (int)range_len)
        );
        auto tV = tensor<device half, dextents<int, 2>, tensor_inline>(
            (device half *)V_ptr, dextents<int, 2>(D, (int)range_len)
        );

        const uint max_q_global = p.q_offset + min(q_base + (uint)BM, p.Q_len) - 1;
        uint effective_len = range_len;
        if (FC_CAUSAL) {
            if (kv_global_base > max_q_global) return;
            effective_len = min(range_len, max_q_global - kv_global_base + 1);
        }

        const uint q_glob = p.q_offset + q_base + sm_row;
        const bool valid_q = (q_base + sm_row) < p.Q_len;

        for (uint kv = 0; kv < effective_len; kv += BN) {
            const uint valid_k = min((uint)BN, range_len - kv);
            const uint tile_kv_global = kv_global_base + kv;
            const bool is_full_unmasked = (!FC_CAUSAL) && (valid_k == (uint)BN);

            // 1. S = Q_tile @ K_tile^T via Metal 4 MPP
            auto sK = tK.slice(0, (int)kv);
            auto cS = mm_qk.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK), float>();
            mm_qk.run(sQ, sK, cS);
            cS.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2A. Pass 1 over sS (ZERO vals[] register array!): find row max
            threadgroup const float * row_s = sS + sm_row * BN + sm_col0;
            float local_max = -INFINITY;

            if (is_full_unmasked) {
                #pragma unroll
                for (uint c = 0; c < COLS_PER_THREAD; c += 4) {
                    float4 v = *(threadgroup const float4 *)(row_s + c);
                    local_max = max(local_max, max(max(v.x, v.y), max(v.z, v.w)));
                }
                local_max *= scale_log2;
            } else {
                #pragma unroll
                for (uint c = 0; c < COLS_PER_THREAD; c += 4) {
                    float4 v = *(threadgroup const float4 *)(row_s + c) * scale_log2;
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j) {
                        const uint k_loc = sm_col0 + c + j;
                        if (k_loc < valid_k && (!FC_CAUSAL || (tile_kv_global + k_loc <= q_glob))) {
                            local_max = max(local_max, v[j]);
                        }
                    }
                }
            }

            float tile_max = local_max;
            #pragma unroll
            for (uint mask = 1; mask < (uint)THREADS_PER_ROW; mask <<= 1) {
                tile_max = max(tile_max, simd_shuffle_xor(tile_max, mask));
            }

            bool row_active = valid_q && (tile_max > -1e30f);
            if (FC_SKIP_PV && row_active && (m_row > -1e30f)) {
                if (tile_max < m_row - skip_thresh_log2) {
                    row_active = false;
                }
            }

            const float new_m = max(m_row, tile_max);
            const bool need_rescale = row_active && (m_row > -1e30f) && (new_m > m_row);
            const float alpha = need_rescale ? exp2(m_row - new_m) : 1.0f;

            if (sm_sub == 0) {
                sAlpha[sm_row] = alpha;
            }
            {
                const bool sg_res = simd_any(need_rescale);
                const bool sg_act = FC_SKIP_PV ? simd_any(row_active) : true;
                if (lane_id == 0) {
                    sSgFlags[tid >> 5] = (sg_res ? 1u : 0u) | (sg_act ? 2u : 0u);
                }
            }

            // 2B. Pass 2 over sS -> exp2 -> write sP (1-cycle SRAM reads, ZERO register pressure!)
            float local_sum = 0.0f;
            threadgroup half4 * dst_p = (threadgroup half4 *)(sP + sm_row * BN + sm_col0);

            if (row_active) {
                if (is_full_unmasked) {
                    #pragma unroll
                    for (uint c = 0; c < COLS_PER_THREAD; c += 4) {
                        float4 v = *(threadgroup const float4 *)(row_s + c);
                        float4 p4 = exp2(fma(v, scale_log2, -new_m));
                        local_sum += (p4.x + p4.y) + (p4.z + p4.w);
                        dst_p[c >> 2] = half4(p4);
                    }
                } else {
                    #pragma unroll
                    for (uint c = 0; c < COLS_PER_THREAD; c += 4) {
                        float4 v = *(threadgroup const float4 *)(row_s + c);
                        float4 p4 = exp2(fma(v, scale_log2, -new_m));
                        #pragma unroll
                        for (uint j = 0; j < 4; ++j) {
                            const uint k_loc = sm_col0 + c + j;
                            if (k_loc >= valid_k || (FC_CAUSAL && (tile_kv_global + k_loc > q_glob))) {
                                p4[j] = 0.0f;
                            }
                        }
                        local_sum += (p4.x + p4.y) + (p4.z + p4.w);
                        dst_p[c >> 2] = half4(p4);
                    }
                }
                float tile_sum = local_sum;
                #pragma unroll
                for (uint mask = 1; mask < (uint)THREADS_PER_ROW; mask <<= 1) {
                    tile_sum += simd_shuffle_xor(tile_sum, mask);
                }
                l_row = l_row * alpha + tile_sum;
                m_row = new_m;
            } else {
                #pragma unroll
                for (uint c = 0; c < COLS_PER_THREAD / 4; ++c) {
                    dst_p[c] = half4(0.0h);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint all_flags = sSgFlags[0] | sSgFlags[1] | sSgFlags[2] | sSgFlags[3];
            if (FC_SKIP_PV && ((all_flags & 2u) == 0u)) {
                continue;
            }

            // 3. Lazy rescale cO
            if ((all_flags & 1u) != 0u) {
                #pragma unroll
                for (uint i = 0; i < cO.get_capacity(); ++i) {
                    if (cO.is_valid_element(i)) {
                        auto idx = cO.get_multidimensional_index(i);
                        cO[i] *= sAlpha[(uint)idx[1]];
                    }
                }
            }

            // 4. O += P_tile @ V_tile via Metal 4 MPP
            auto sV = tV.slice(0, (int)kv);
            mm_pv.run(tP, sV, cO);
        }
    };

    if (FC_HAS_PREFIX) {
        process_kv_range(Kp_head, Vp_head, p.prefix_len, 0);
        process_kv_range(Ki_head, Vi_head, img_kv_len, p.prefix_len);
    } else {
        process_kv_range(Ki_head, Vi_head, img_kv_len, 0);
    }

    if (sm_sub == 0) {
        sInvL[sm_row] = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            cO[i] *= sInvL[(uint)idx[1]];
        }
    }

    const uint hidden = p.num_heads * D;
    const uint out_col_base = head * D;
    const ulong out_row_base = (ulong)(p.q_row_offset + q_base);

    if (FC_OUT_F16) {
        auto cOH = mm_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(sV_dummy), half>();
        #pragma unroll
        for (uint i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) cOH[i] = half(cO[i]);
        }
        auto tO = tensor<device half, dextents<int, 2>, tensor_inline>(
            (device half *)O_raw, dextents<int, 2>((int)hidden, (int)(p.q_row_offset + p.Q_len))
        );
        auto sO = tO.slice((int)out_col_base, (int)out_row_base);
        cOH.store(sO);
    } else if (FC_OUT_BF16) {
        auto cOB = mm_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(sV_dummy), bfloat>();
        #pragma unroll
        for (uint i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) cOB[i] = bfloat(cO[i]);
        }
        auto tO = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            (device bfloat *)O_raw, dextents<int, 2>((int)hidden, (int)(p.q_row_offset + p.Q_len))
        );
        auto sO = tO.slice((int)out_col_base, (int)out_row_base);
        cOB.store(sO);
    } else {
        auto tO = tensor<device float, dextents<int, 2>, tensor_inline>(
            (device float *)O_raw, dextents<int, 2>((int)hidden, (int)(p.q_row_offset + p.Q_len))
        );
        auto sO = tO.slice((int)out_col_base, (int)out_row_base);
        cO.store(sO);
    }
}

template [[host_name("qwen_flash_attn_128_mpp_64x64")]]
kernel void qwen_flash_attn_128_mpp_impl<64, 64, 4>(
    device const half *, device const half *, device const half *,
    device const half *, device const half *, device void *,
    constant FlashAttnParams &, uint2, uint, uint);

template [[host_name("qwen_flash_attn_128_mpp_64x32")]]
kernel void qwen_flash_attn_128_mpp_impl<64, 32, 4>(
    device const half *, device const half *, device const half *,
    device const half *, device const half *, device void *,
    constant FlashAttnParams &, uint2, uint, uint);

template [[host_name("qwen_flash_attn_128_mpp_32x64")]]
kernel void qwen_flash_attn_128_mpp_impl<32, 64, 4>(
    device const half *, device const half *, device const half *,
    device const half *, device const half *, device void *,
    constant FlashAttnParams &, uint2, uint, uint);

template [[host_name("qwen_flash_attn_128_mpp_16x64")]]
kernel void qwen_flash_attn_128_mpp_impl<16, 64, 4>(
    device const half *, device const half *, device const half *,
    device const half *, device const half *, device void *,
    constant FlashAttnParams &, uint2, uint, uint);
