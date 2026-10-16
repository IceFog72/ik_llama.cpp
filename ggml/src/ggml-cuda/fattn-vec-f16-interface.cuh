#pragma once

#include "common.cuh"

void ggml_cuda_flash_attn_ext_vec_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_fattn_vec_f16_is_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);

// Residency-gated decode path that keeps the 256-wide Q4 K/V cache quantized.
// The same predicate is used by capability reporting and dispatch.
bool ggml_cuda_fattn_vec_f16_direct_quantized_is_supported(
        ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
