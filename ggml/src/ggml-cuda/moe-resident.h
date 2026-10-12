#pragma once
#include "ggml-backend.h"

// Capture/replay only a resident complete-FFN pair. The caller provides a
// stable identity for this layer/window shape; routing remains device data.
extern "C" GGML_API enum ggml_status ggml_backend_cuda_moe_graph_compute(ggml_backend_t backend,
        struct ggml_cgraph * graph, const void * graph_key);

// Scheduler-private masked row merge. NULL src clears CPU-assigned rows.
// The launch is asynchronous on the backend stream. Tensors must be CUDA,
// contiguous F32 [width, top_k, tokens] rows with contiguous I32
// [top_k, tokens] IDs.
extern "C" GGML_API void ggml_backend_cuda_moe_copy_rows(ggml_backend_t backend,
        ggml_tensor * dst, const ggml_tensor * src, const ggml_tensor * ids);
