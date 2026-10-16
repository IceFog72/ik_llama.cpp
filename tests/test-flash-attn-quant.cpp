#include <ggml.h>
#include <ggml-backend.h>

#ifdef GGML_USE_CUDA
#include <ggml-cuda.h>
#include "../ggml/src/ggml-cuda/moe-resident.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

static int failures = 0;

static void check(bool ok, const char * message) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

#ifdef GGML_USE_CUDA
static void test_pair(ggml_backend_t backend, ggml_type type_v, int64_t kv) {
    constexpr int64_t head = 256;
    constexpr int64_t q_heads = 16;
    constexpr int64_t kv_heads = 2;
    constexpr int64_t q_tokens = 1;
    const int64_t mask_rows = GGML_PAD(q_tokens, GGML_KQ_MASK_PAD);

    ggml_init_params params = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    check(ctx != nullptr, "attention test context allocates");
    if (!ctx) return;

    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head, q_tokens, q_heads, 1);
    auto * k = ggml_new_tensor_4d(ctx, GGML_TYPE_Q4_0, head, kv, kv_heads, 1);
    auto * v = ggml_new_tensor_4d(ctx, type_v, head, kv, kv_heads, 1);
    auto * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, mask_rows, 1, 1);
    auto * out = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f / std::sqrt(float(head)), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(out, GGML_PREC_DEFAULT);
    ggml_set_output(out);

    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "attention test CUDA buffer allocates");
    if (!buffer) {
        ggml_free(ctx);
        return;
    }

    std::vector<float> q_values(ggml_nelements(q));
    for (size_t i = 0; i < q_values.size(); ++i)
        q_values[i] = 0.01f * float(int((i * 17 + 3) % 61) - 30);

    auto quantize = [](ggml_tensor * tensor, float scale) {
        std::vector<float> values(ggml_nelements(tensor));
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = scale * float(int((i * 19 + 11) % 71) - 35);
        std::vector<uint8_t> encoded(ggml_nbytes(tensor));
        ggml_quantize_chunk(tensor->type, values.data(), encoded.data(), 0,
                ggml_nrows(tensor), tensor->ne[0], nullptr, nullptr);
        ggml_backend_tensor_set(tensor, encoded.data(), 0, encoded.size());
    };

    ggml_backend_tensor_set(q, q_values.data(), 0, q_values.size() * sizeof(float));
    quantize(k, 0.02f);
    quantize(v, 0.015f);

    std::vector<ggml_fp16_t> mask_values(size_t(kv * mask_rows));
    for (int64_t row = 0; row < mask_rows; ++row) for (int64_t col = 0; col < kv; ++col) {
        // Keep the first half visible and mask the rest. This exercises the
        // actual cache mask while retaining a valid one-query causal shape.
        const float value = col < kv / 2 ? 0.0f : -INFINITY;
        mask_values[size_t(row * kv + col)] = ggml_fp32_to_fp16(value);
    }
    ggml_backend_tensor_set(mask, mask_values.data(), 0, mask_values.size() * sizeof(ggml_fp16_t));

    auto graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, out);

    // Baseline: the existing MMA/WMMA route with the residency dispatch gate
    // cleared. The graph is then replayed after the gate is enabled; the CUDA
    // policy setter invalidates graph captures before the second run.
    ggml_backend_cuda_moe_profile(backend, nullptr, 0, 0);
    ggml_backend_cuda_moe_set_resident_policy(backend, 0, 0);
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "quantized attention baseline computes");
    std::vector<float> baseline(ggml_nelements(out));
    ggml_backend_tensor_get(out, baseline.data(), 0, ggml_nbytes(out));

    ggml_backend_cuda_moe_set_resident_policy(backend, 1, int(kv_heads));
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
            "quantized attention direct path computes");
    std::vector<float> direct(ggml_nelements(out));
    ggml_backend_tensor_get(out, direct.data(), 0, ggml_nbytes(out));

    double squared_error = 0.0;
    double reference_energy = 0.0;
    float maximum_error = 0.0f;
    bool finite = true;
    for (size_t i = 0; i < direct.size(); ++i) {
        finite = finite && std::isfinite(baseline[i]) && std::isfinite(direct[i]);
        const float error = std::fabs(baseline[i] - direct[i]);
        maximum_error = std::max(maximum_error, error);
        squared_error += double(error) * error;
        reference_energy += double(baseline[i]) * baseline[i];
    }
    const double nmse = reference_energy > 0 ? squared_error / reference_energy : squared_error;
    check(finite, "quantized attention baseline and direct outputs are finite");
    check(nmse <= 5e-4, "direct quantized attention stays within the existing NMSE tolerance");
    check(maximum_error < 0.25f, "direct quantized attention has bounded pointwise error");
    fprintf(stderr, "flash-attn quant type=%s kv=%lld nmse=%.8g max=%.8g\n",
            ggml_type_name(type_v), (long long) kv, nmse, maximum_error);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}
#endif

int main() {
#ifdef GGML_USE_CUDA
    auto backend = ggml_backend_cuda_init(0, nullptr, nullptr);
    if (!backend) {
        fprintf(stderr, "CUDA backend unavailable; skipping quantized attention test\n");
        return 0;
    }
    // Both the fallback MMA path and the direct vector path use the model's
    // 256-column KV padding contract.
    for (const int64_t kv : { 256, 20480, 51200 }) {
        test_pair(backend, GGML_TYPE_Q4_0, kv);
        test_pair(backend, GGML_TYPE_Q8_0, kv);
    }
    ggml_backend_free(backend);
#else
    fprintf(stderr, "CUDA support is disabled; skipping quantized attention test\n");
#endif
    return failures == 0 ? 0 : 1;
}
