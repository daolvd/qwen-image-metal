#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

extern "C" void qwen_metal_set_native_attention(bool dit, bool vae);

static void check(bool valid, const char * error) {
    if (!valid) {
        throw std::runtime_error(error);
    }
}

static std::vector<float> sample(ggml_tensor * tensor, std::mt19937 & rng) {
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<float> data(ggml_nelements(tensor));
    for (float & x : data) {
        x = dist(rng);
    }
    if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> half(data.size());
        ggml_fp32_to_fp16_row(data.data(), half.data(), data.size());
        ggml_backend_tensor_set(tensor, half.data(), 0, ggml_nbytes(tensor));
        ggml_fp16_to_fp32_row(half.data(), data.data(), data.size());
    } else {
        ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
    }
    return data;
}

static void run(int d, int nq, int nk, int heads, int kv_heads, int batches,
                bool masked, bool native, bool verify) {
    qwen_metal_set_native_attention(native && d == 128, native && d == 1152);
    auto * ctx = ggml_init({2 * 1024 * 1024, nullptr, true});
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, nq, heads, batches);
    auto * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, nk, kv_heads, batches);
    auto * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, nk, kv_heads, batches);
    auto * mask = masked ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nk, nq) : nullptr;
    const float scale = 1.0f / std::sqrt(float(d));

    ggml_tensor * result;
    if (native || d == 128) {
        result = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, 0.0f);
    } else {
        auto * kf = ggml_cast(ctx, k, GGML_TYPE_F32);
        auto * vf = ggml_cast(ctx, v, GGML_TYPE_F32);
        auto * scores = ggml_mul_mat(ctx, kf, q);
        ggml_prec_set_acc(scores, GGML_PREC_F32);
        auto * prob = ggml_soft_max_ext(ctx, scores, mask, scale, 0.0f);
        result = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, vf)), prob);
    }
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    auto backend = ggml_backend_metal_init();
    check(backend && ggml_backend_supports_op(backend, result), "Metal graph is unsupported");
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "Metal buffer allocation failed");

    std::mt19937 rng(42);
    auto queries = sample(q, rng);
    auto keys = sample(k, rng);
    auto values = sample(v, rng);
    std::vector<ggml_fp16_t> biases;
    if (masked) {
        biases.resize(size_t(nq) * nk);
        for (int i = 0; i < nq; ++i) {
            for (int j = 0; j < nk; ++j) {
                // Include an empty row and empty initial/final key tiles.
                const float bias = i != 0 && (i + j) % 3 != 0 && (i % 2 == 0 || j >= 2 * nk / 3)
                    ? float(j % 5) * 0.125f : -std::numeric_limits<float>::infinity();
                biases[size_t(i) * nk + j] = ggml_fp32_to_fp16(bias);
            }
        }
        ggml_backend_tensor_set(mask, biases.data(), 0, ggml_nbytes(mask));
    }

    std::vector<double> times;
    for (int i = 0; i < (verify ? 1 : 6); ++i) {
        const auto start = std::chrono::steady_clock::now();
        check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "Metal graph failed");
        ggml_backend_synchronize(backend);
        const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
        if (i != 0) {
            times.push_back(elapsed.count());
        }
    }
    if (verify) {
        std::vector<float> output(ggml_nelements(result));
        ggml_backend_tensor_get(result, output.data(), 0, ggml_nbytes(result));
        std::vector<double> logits(nk);
        float max_error = 0.0f;
        for (int b = 0; b < batches; ++b) {
            for (int h = 0; h < heads; ++h) {
                const int kh = h / (heads / kv_heads);
                const size_t kv = size_t(b * kv_heads + kh) * nk * d;
                for (int i = 0; i < nq; ++i) {
                    const size_t qi = size_t((b * heads + h) * nq + i) * d;
                    const size_t oi = size_t((b * nq + i) * heads + h) * d;
                    for (int j = 0; j < nk; ++j) {
                        double dot = 0.0;
                        for (int ch = 0; ch < d; ++ch) {
                            const float qh = ggml_fp16_to_fp32(ggml_fp32_to_fp16(queries[qi + ch]));
                            dot += qh * keys[kv + size_t(j) * d + ch];
                        }
                        logits[j] = dot * scale + (masked ? ggml_fp16_to_fp32(biases[size_t(i) * nk + j]) : 0.0f);
                    }
                    const double peak = *std::max_element(logits.begin(), logits.end());
                    double total = 0.0;
                    for (double & logit : logits) {
                        logit = std::isfinite(peak) ? std::exp(logit - peak) : 0.0;
                        total += logit;
                    }
                    for (int ch = 0; ch < d; ++ch) {
                        double expected = 0.0;
                        for (int j = 0; j < nk; ++j) {
                            expected += logits[j] * values[kv + size_t(j) * d + ch];
                        }
                        if (total > 0.0) {
                            expected /= total;
                        }
                        check(std::isfinite(output[oi + ch]), "Nonfinite output");
                        max_error = std::max(max_error, float(std::abs(expected - output[oi + ch])));
                    }
                }
            }
        }
        std::printf("head=%d queries=%d keys=%d heads=%d batches=%d mask=%d max_abs_error=%.7f\n",
                    d, nq, nk, heads, batches, masked, max_error);
        check(max_error < 0.001f, "Attention output disagrees with CPU reference");
    } else {
        std::sort(times.begin(), times.end());
        std::printf("head=%d queries=%d keys=%d heads=%d mask=%d native=%d median_ms=%.3f\n",
                    d, nq, nk, heads, masked, native, times[times.size() / 2]);
    }
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
    ggml_free(ctx);
}

static void run_mm(ggml_type type, int k, int n, int tokens) {
    auto * ctx = ggml_init({2 * 1024 * 1024, nullptr, true});
    auto * w = ggml_new_tensor_2d(ctx, type, k, n);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, tokens);
    auto * y = ggml_mul_mat(ctx, w, x);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto backend = ggml_backend_metal_init();
    check(backend != nullptr, "no metal");
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::mt19937 rng(1);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<float> xf(size_t(k) * tokens), wf(size_t(k) * n);
    for (auto & v : xf) v = dist(rng);
    for (auto & v : wf) v = dist(rng) * 0.05f;
    ggml_backend_tensor_set(x, xf.data(), 0, ggml_nbytes(x));
    std::vector<uint8_t> wq(ggml_nbytes(w));
    if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(wf.data(), (ggml_fp16_t *) wq.data(), wf.size());
    } else {
        ggml_quantize_chunk(type, wf.data(), wq.data(), 0, n, k, nullptr);
    }
    ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
    std::vector<double> times;
    for (int i = 0; i < 8; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(backend, graph);
        ggml_backend_synchronize(backend);
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (i >= 2) times.push_back(ms);
    }
    std::sort(times.begin(), times.end());
    std::vector<float> out(size_t(n) * tokens);
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
    // spot-check a few outputs against dequantized weights
    std::vector<float> wd(size_t(k) * n);
    if (type == GGML_TYPE_F16) ggml_fp16_to_fp32_row((ggml_fp16_t *) wq.data(), wd.data(), wd.size());
    else ggml_get_type_traits(type)->to_float(wq.data(), wd.data(), wd.size());
    double err = 0, ref = 0;
    for (int t : {0, tokens / 2, tokens - 1}) for (int r : {0, n / 3, n - 1}) {
        double dot = 0;
        for (int c = 0; c < k; ++c) dot += double(wd[size_t(r) * k + c]) * xf[size_t(t) * k + c];
        err = std::max(err, std::abs(dot - out[size_t(t) * n + r]));
        ref = std::max(ref, std::abs(dot));
    }
    const double ms = times[times.size() / 2];
    std::printf("mm %-5s k=%d n=%d tokens=%d median_ms=%.3f tflops=%.2f rel_err=%.2e\n",
                ggml_type_name(type), k, n, tokens, ms, 2.0 * k * n * tokens / ms / 1e9, err / ref);
    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    try {
        const std::string_view mode = argc > 1 ? argv[1] : "check";
        if (mode == "check") {
            run(128, 17, 59, 4, 2, 2, true, true, true);
            run(1152, 11, 41, 1, 1, 1, false, true, true);
            run(1152, 9, 11, 1, 1, 1, true, true, true);
        } else if (mode == "dit") {
            for (bool native : {false, true}) {
                run(128, 1024, 1083, 32, 32, 1, false, native, false);
                run(128, 59, 59, 32, 32, 1, true, native, false);
            }
        } else if (mode == "mm") {
            const int t = argc > 2 ? std::stoi(argv[2]) : 4200;
            for (auto ty : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_F16}) {
                run_mm(ty, 4096, 4096, t);
                run_mm(ty, 4096, 12288, t);
                run_mm(ty, 12288, 4096, t);
            }
        } else if (mode == "attn") {
            for (bool native : {false, true}) run(128, 4200, 4200, 32, 32, 1, false, native, false);
        } else if (mode == "vae") {
            const int tokens = argc > 2 ? std::stoi(argv[2]) : 4096;
            for (bool native : {false, true}) {
                run(1152, tokens, tokens, 1, 1, 1, false, native, false);
            }
        } else {
            throw std::runtime_error("expected check, dit, or vae [tokens]");
        }
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
