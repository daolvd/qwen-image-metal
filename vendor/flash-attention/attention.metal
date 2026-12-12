// Tiled scaled dot-product attention with online softmax. Q/K/V and
// P*V use half inputs to the SIMD matrix units. Logits, normalization and
// output accumulators use float.
template <uint D>
kernel void qwen_flash_attention(
        constant qwen_flash_params & p [[buffer(0)]],
        device const float * q [[buffer(1)]],
        device const half * k [[buffer(2)]],
        device const half * v [[buffer(3)]],
        device const half * mask [[buffer(4)]],
        device float * output [[buffer(5)]],
        uint3 tile [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint rows = QWEN_FLASH_ROWS;
    constexpr uint groups = QWEN_FLASH_SIMDGROUPS;
    constexpr uint columns = groups * 8;
    constexpr uint fragments = D / (groups * 8);
    static_assert(rows * D * sizeof(half) + rows * columns * (sizeof(float) + sizeof(half)) +
                  (rows * 8 + groups * 64) * sizeof(float) <= QWEN_FLASH_MAX_SMEM,
                  "attention tile exceeds the dispatch memory budget");

    threadgroup half queries[rows * D];
    threadgroup float scores[rows * columns];
    threadgroup half weights[rows * columns];
    threadgroup float factors[rows * 8];
    threadgroup float tails[groups * 64];

    const uint q0 = tile.x * rows;
    const uint live_rows = min(rows, p.nq - q0);
    const uint head = tile.y / (p.nh / p.kh);
    q += size_t(tile.z) * p.qb + size_t(tile.y) * p.qh + size_t(q0) * p.qr;
    k += size_t(tile.z) * p.kz + size_t(head) * p.ks;
    v += size_t(tile.z) * p.vz + size_t(head) * p.vs;
    if (p.mh != 0) {
        mask += size_t(tile.z % p.mb) * p.mz + size_t(tile.y % p.mh) * p.ms + size_t(q0) * p.mr;
    }
    output += ((size_t(tile.z) * p.nq + q0) * p.nh + tile.y) * D;

    for (uint i = tid; i < rows * D; i += groups * 32) {
        const uint row = i / D;
        queries[i] = row < live_rows ? half(q[size_t(row) * p.qr + i % D]) : half(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Two query rows share a SIMD group. Each 16-lane half reduces
    // the logits and probability sums for one row independently.
    const uint row = tid / 16;
    const uint softmax_lane = tid % 16;
    float running_max = -FLT_MAX;
    float denominator = 0.0f;
    simdgroup_float8x8 numerator[fragments];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < fragments; ++i) {
        numerator[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    for (uint start = 0; start < p.nk; start += columns) {
        const uint key0 = start + sg * 8;
        if (key0 < p.nk) {
            // Shift the final partial fragment backwards so its device loads
            // stay in bounds. Its overlapping columns get zero weight below.
            const uint key_load = min(key0, p.nk - 8);
            device const half * keys = k + size_t(key_load) * p.kr;
            auto dots = make_filled_simdgroup_matrix<float, 8>(0.0f);
            #pragma clang loop unroll_count(4)
            for (uint ch = 0; ch < D; ch += 8) {
                simdgroup_half8x8 qm, km;
                simdgroup_load(qm, queries + ch, D);
                simdgroup_load(km, keys + ch, p.kr, 0, true);
                simdgroup_multiply_accumulate(dots, qm, km, dots);
            }
            simdgroup_store(dots, scores + sg * 8, columns);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float logits[2];
        bool valid[2];
        float next_max = running_max;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i) {
            const uint col = softmax_lane + i * 16;
            const uint block = start + (col / 8) * 8;
            const uint key = min(block, p.nk - 8) + col % 8;
            valid[i] = row < live_rows && block < p.nk && key >= block;
            logits[i] = -FLT_MAX;
            if (valid[i]) {
                const float bias = p.mh != 0 ? float(mask[size_t(row) * p.mr + key]) : 0.0f;
                // Match the GGML mask sentinel even with Metal fast math.
                valid[i] = as_type<uint>(bias) != 0xff800000u;
                if (valid[i]) {
                    logits[i] = fma(scores[row * columns + col], p.scale, bias);
                }
            }
            next_max = max(next_max, logits[i]);
        }
        for (ushort offset = 8; offset > 0; offset /= 2) {
            next_max = max(next_max, simd_shuffle_xor(next_max, offset));
        }
        const float rescale = denominator == 0.0f ? 0.0f : fast::exp(running_max - next_max);
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i) {
            const float probability = valid[i] ? fast::exp(logits[i] - next_max) : 0.0f;
            weights[row * columns + softmax_lane + i * 16] = half(probability);
            sum += probability;
        }
        for (ushort offset = 8; offset > 0; offset /= 2) {
            sum += simd_shuffle_xor(sum, offset);
        }
        denominator = fma(denominator, rescale, sum);
        running_max = next_max;
        if (softmax_lane < 8) {
            factors[row * 8 + softmax_lane] = rescale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 rescale_matrix;
        simdgroup_load(rescale_matrix, factors, 8);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < fragments; ++i) {
            numerator[i].thread_elements() *= rescale_matrix.thread_elements();
        }
        #pragma clang loop unroll(full)
        for (uint block = 0; block < columns; block += 8) {
            if (start + block < p.nk) {
                const uint key_load = min(start + block, p.nk - 8);
                device const half * values = v + size_t(key_load) * p.vr;
                simdgroup_half8x8 probabilities;
                simdgroup_load(probabilities, weights + block, columns);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < fragments; ++i) {
                    const uint ch = (i * groups + sg) * 8;
                    simdgroup_half8x8 vm;
                    simdgroup_load(vm, values + ch, p.vr);
                    simdgroup_multiply_accumulate(numerator[i], probabilities, vm, numerator[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (softmax_lane < 8) {
        factors[row * 8 + softmax_lane] = denominator > 0.0f ? 1.0f / denominator : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 normalization;
    simdgroup_load(normalization, factors, 8);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < fragments; ++i) {
        const uint ch = (i * groups + sg) * 8;
        numerator[i].thread_elements() *= normalization.thread_elements();
        if (live_rows == rows) {
            simdgroup_store(numerator[i], output + ch, size_t(p.nh) * D);
        } else {
            threadgroup float * scratch = tails + sg * 64;
            simdgroup_store(numerator[i], scratch, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint index = lane; index < live_rows * 8; index += 32) {
                output[size_t(index / 8) * p.nh * D + ch + index % 8] = scratch[index];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
typedef decltype(qwen_flash_attention<128>) qwen_flash_kernel;
template [[host_name("qwen_flash_attention_1152")]] kernel qwen_flash_kernel qwen_flash_attention<1152>;

// Head width 128 for M3-class GPUs. Each SIMD group owns 8 query rows whose
// Q fragments, running softmax state and output accumulators stay in
// registers. K/V tiles are staged once per threadgroup and shared by all four
// SIMD groups. Lanes sharing a matrix row differ in bits 0 and 3.
kernel void qwen_flash_attention_128(
        constant qwen_flash_params & p [[buffer(0)]],
        device const float * q [[buffer(1)]],
        device const half * k [[buffer(2)]],
        device const half * v [[buffer(3)]],
        device const half * mask [[buffer(4)]],
        device float * output [[buffer(5)]],
        uint3 tile [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 128;
    constexpr uint KEYS = 32;
    constexpr uint LD = D + 8;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float EMPTY = -1.0e30f;

    threadgroup half ks[KEYS * LD];
    threadgroup half vs[KEYS * LD];

    const uint head = tile.y / (p.nh / p.kh);
    k += size_t(tile.z) * p.kz + size_t(head) * p.ks;
    v += size_t(tile.z) * p.vz + size_t(head) * p.vs;
    q += size_t(tile.z) * p.qb + size_t(tile.y) * p.qh;

    const ushort qid = lane / 4;
    const ushort fm = (qid & 4) + ((lane / 2) % 4);
    const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;
    const uint row = tile.x * QWEN_FLASH128_ROWS + sg * 8 + fm;
    const bool live = row < p.nq;
    if (p.mh != 0) {
        mask += size_t(tile.z % p.mb) * p.mz + size_t(tile.y % p.mh) * p.ms + size_t(live ? row : 0) * p.mr;
    }

    simdgroup_half8x8 qf[D / 8];
    #pragma clang loop unroll(full)
    for (uint c = 0; c < D / 8; ++c) {
        device const float * src = q + size_t(live ? row : 0) * p.qr + c * 8 + fn;
        qf[c].thread_elements()[0] = live ? half(src[0]) : half(0);
        qf[c].thread_elements()[1] = live ? half(src[1]) : half(0);
    }
    simdgroup_float8x8 o[D / 8];
    #pragma clang loop unroll(full)
    for (uint c = 0; c < D / 8; ++c) {
        o[c] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    float running_max = EMPTY;
    float denominator = 0.0f;
    const float scale = p.scale * LOG2E;

    for (uint start = 0; start < p.nk; start += KEYS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint i = tid; i < KEYS * D / 8; i += 128) {
            const uint r = i / (D / 8);
            const uint c = (i % (D / 8)) * 8;
            const uint key = start + r;
            uint4 kv = uint4(0);
            uint4 vv = uint4(0);
            if (key < p.nk) {
                kv = *(device const uint4 *)(k + size_t(key) * p.kr + c);
                vv = *(device const uint4 *)(v + size_t(key) * p.vr + c);
            }
            *(threadgroup uint4 *)(ks + r * LD + c) = kv;
            *(threadgroup uint4 *)(vs + r * LD + c) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s[KEYS / 8];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < KEYS / 8; ++j) {
            s[j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        #pragma clang loop unroll(full)
        for (uint c = 0; c < D / 8; ++c) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < KEYS / 8; ++j) {
                simdgroup_half8x8 km;
                simdgroup_load(km, ks + j * 8 * LD + c * 8, LD, 0, true);
                simdgroup_multiply_accumulate(s[j], qf[c], km, s[j]);
            }
        }

        float logits[KEYS / 4];
        float tile_max = EMPTY;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < KEYS / 8; ++j) {
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 2; ++e) {
                const uint key = start + j * 8 + fn + e;
                float logit = EMPTY;
                if (key < p.nk) {
                    const float bias = p.mh != 0 ? float(mask[key]) : 0.0f;
                    // Match the GGML mask sentinel even with Metal fast math.
                    if (as_type<uint>(bias) != 0xff800000u) {
                        logit = fma(s[j].thread_elements()[e], scale, bias * LOG2E);
                    }
                }
                logits[j * 2 + e] = logit;
                tile_max = max(tile_max, logit);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
        const float next_max = max(running_max, tile_max);
        const float alpha = fast::exp2(running_max - next_max);
        running_max = next_max;

        float sum = 0.0f;
        simdgroup_half8x8 pm[KEYS / 8];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < KEYS / 8; ++j) {
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 2; ++e) {
                const float logit = logits[j * 2 + e];
                const float prob = logit > 0.5f * EMPTY ? fast::exp2(logit - next_max) : 0.0f;
                sum += prob;
                pm[j].thread_elements()[e] = half(prob);
            }
        }
        denominator = fma(denominator, alpha, sum);
        #pragma clang loop unroll(full)
        for (uint c = 0; c < D / 8; ++c) {
            o[c].thread_elements() *= alpha;
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < KEYS / 8; ++j) {
            #pragma clang loop unroll(full)
            for (uint c = 0; c < D / 8; ++c) {
                simdgroup_half8x8 vm;
                simdgroup_load(vm, vs + j * 8 * LD + c * 8, LD);
                simdgroup_multiply_accumulate(o[c], pm[j], vm, o[c]);
            }
        }
    }

    denominator += simd_shuffle_xor(denominator, ushort(1));
    denominator += simd_shuffle_xor(denominator, ushort(8));
    const float inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
    if (live) {
        device float * dst = output + ((size_t(tile.z) * p.nq + row) * p.nh + tile.y) * D + fn;
        #pragma clang loop unroll(full)
        for (uint c = 0; c < D / 8; ++c) {
            dst[c * 8] = o[c].thread_elements()[0] * inverse;
            dst[c * 8 + 1] = o[c].thread_elements()[1] * inverse;
        }
    }
}
