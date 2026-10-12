// Opt-in numerical regression for embedded MTP output selection and state.
// Run manually with a local MTP GGUF; --gpu uses the hybrid CUDA placement.
#include "llama.h"
#include "../common/common.h"
#include "../common/speculative.h"
#include "../src/llama-spec-features.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct outputs {
    std::vector<float> logits;
    std::vector<float> hidden;
};

bool finite(const std::vector<float> & values) {
    return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
}

bool exact(const char * label, const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        std::fprintf(stderr, "FAIL %s: count %zu != %zu\n", label, a.size(), b.size());
        return false;
    }
    if (!finite(a) || !finite(b)) {
        std::fprintf(stderr, "FAIL %s: non-finite values\n", label);
        return false;
    }
    const bool same = std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    std::fprintf(stderr, "%s: count=%zu bit_exact=%s\n", label, a.size(), same ? "yes" : "no");
    return same;
}

bool compare_logits(const char * label, const std::vector<float> & reference,
        const std::vector<float> & selected, double max_nmse,
        bool enforce_nmse, bool * top1_agrees = nullptr) {
    if (reference.empty() || reference.size() != selected.size()) {
        std::fprintf(stderr, "FAIL %s: invalid logit count %zu vs %zu\n",
                label, reference.size(), selected.size());
        return false;
    }
    if (!finite(reference) || !finite(selected)) {
        std::fprintf(stderr, "FAIL %s: non-finite logits\n", label);
        return false;
    }
    double err2 = 0.0, ref2 = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < reference.size(); ++i) {
        const double delta = double(reference[i]) - selected[i];
        err2 += delta * delta;
        ref2 += double(reference[i]) * reference[i];
        max_abs = std::max(max_abs, float(std::fabs(delta)));
    }
    const double nmse = ref2 > 0.0 ? err2 / ref2 : err2;
    const auto argmax = [](const std::vector<float> & v) {
        return size_t(std::max_element(v.begin(), v.end()) - v.begin());
    };
    const bool same_top1 = argmax(reference) == argmax(selected);
    if (top1_agrees) *top1_agrees = same_top1;
    std::fprintf(stderr, "%s: count=%zu max_abs=%g NMSE=%g top1_agrees=%s%s\n",
            label, reference.size(), max_abs, nmse, same_top1 ? "yes" : "no",
            enforce_nmse && nmse > max_nmse ? " FAIL" : "");
    return !enforce_nmse || nmse <= max_nmse;
}

void report_diagnostic_delta(const char * label, const std::vector<float> & reference,
        const std::vector<float> & actual) {
    if (reference.size() != actual.size() || !finite(reference) || !finite(actual)) {
        std::fprintf(stderr, "%s: unavailable (counts %zu vs %zu or non-finite data)\n",
                label, reference.size(), actual.size());
        return;
    }
    double err2 = 0.0, ref2 = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < reference.size(); ++i) {
        const double delta = double(reference[i]) - actual[i];
        err2 += delta * delta;
        ref2 += double(reference[i]) * reference[i];
        max_abs = std::max(max_abs, float(std::fabs(delta)));
    }
    std::fprintf(stderr, "%s: count=%zu max_abs=%g NMSE=%g (diagnostic only)\n",
            label, reference.size(), max_abs, ref2 > 0.0 ? err2 / ref2 : err2);
}

llama_context * make_context(llama_model * model, uint32_t n_ubatch) {
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = 32;
    cp.n_ubatch = n_ubatch;
    cp.n_seq_max = 1;
    cp.n_threads = 6;
    cp.n_threads_batch = 6;
    cp.mtp = true;
    cp.embeddings = false;
    cp.flash_attn = false;
    return llama_init_from_model(model, cp);
}

bool decode(llama_context * ctx, const std::vector<llama_token> & tokens, bool all_logits, int32_t start_pos = 0) {
    auto batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
    batch.n_tokens = (int32_t) tokens.size();
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        batch.token[i] = tokens[size_t(i)];
        batch.pos[i] = start_pos + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = all_logits || i + 1 == batch.n_tokens;
    }
    const int status = llama_decode(ctx, batch);
    llama_batch_free(batch);
    std::fprintf(stderr, "decode ubatch=%u all_logits=%d status=%d kv_tokens=%d\n",
            llama_n_ubatch(ctx), all_logits, status, llama_get_kv_cache_token_count(ctx));
    return status == 0;
}

std::vector<uint8_t> sequence_state(llama_context * ctx) {
    const size_t size = llama_state_seq_get_size(ctx, 0, 0);
    std::vector<uint8_t> state(size);
    const size_t written = size ? llama_state_seq_get_data(ctx, state.data(), state.size(), 0, 0) : 0;
    if (size == 0 || written != size) {
        std::fprintf(stderr, "FAIL sequence state save: allocated=%zu written=%zu\n", size, written);
        return {};
    }
    return state;
}

bool exact_bytes(const char * label, const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    const bool same = !a.empty() && a.size() == b.size() &&
            std::memcmp(a.data(), b.data(), a.size()) == 0;
    std::fprintf(stderr, "%s: bytes=%zu bit_exact=%s\n", label, a.size(), same ? "yes" : "no");
    return same;
}

std::vector<float> last_logits(llama_context * ctx, int32_t n_vocab);
std::vector<float> hidden_rows(llama_context * ctx, int32_t rows, int32_t width);

bool test_warmup_kv_equivalence(llama_model * model, const std::vector<llama_token> & tokens,
        int32_t vocab, int32_t width) {
    bool ok = true;
    std::vector<float> prompt_hidden(tokens.size() * size_t(width));
    for (size_t i = 0; i < prompt_hidden.size(); ++i) {
        prompt_hidden[i] = float(int(i % 37) - 18) / 100.0f;
    }
    std::vector<float> next_hidden(static_cast<size_t>(width), 0.0f);
    for (size_t i = 0; i < next_hidden.size(); ++i) {
        next_hidden[i] = float(int(i % 29) - 14) / 50.0f;
    }
    auto * warm = make_context(model, 32);
    auto * full = make_context(model, 32);
    if (!warm || !full) {
        std::fprintf(stderr, "FAIL warmup comparison context initialization\n");
        if (warm) llama_free(warm);
        if (full) llama_free(full);
        return false;
    }
    ok &= llama_set_draft_input_hidden_state_copy(warm, prompt_hidden.data(), prompt_hidden.size());
    llama_set_mtp_op_type(warm, MTP_OP_WARMUP);
    const bool warm_decoded = decode(warm, tokens, false);
    ok &= llama_set_draft_input_hidden_state_copy(full, prompt_hidden.data(), prompt_hidden.size());
    llama_set_mtp_op_type(full, MTP_OP_UPDATE_ACCEPTED);
    const bool full_decoded = decode(full, tokens, false);
    ok &= warm_decoded && full_decoded;
    if (warm_decoded && full_decoded) {
        const auto warm_kv = sequence_state(warm);
        const auto full_kv = sequence_state(full);
        ok &= exact_bytes("MTP warmup-vs-full sequence KV state", full_kv, warm_kv);

        const std::vector<llama_token> next_token{tokens.back()};
        ok &= llama_set_draft_input_hidden_state_copy(warm, next_hidden.data(), next_hidden.size());
        ok &= llama_set_draft_input_hidden_state_copy(full, next_hidden.data(), next_hidden.size());
        llama_set_mtp_op_type(warm, MTP_OP_DRAFT_GEN);
        llama_set_mtp_op_type(full, MTP_OP_DRAFT_GEN);
        const bool warm_draft = decode(warm, next_token, true, (int32_t) tokens.size());
        const bool full_draft = decode(full, next_token, true, (int32_t) tokens.size());
        ok &= warm_draft && full_draft;
        if (warm_draft && full_draft) {
            bool top1_agrees = false;
            ok &= compare_logits("MTP warmup-vs-full next draft logits",
                    last_logits(full, vocab), last_logits(warm, vocab), 1e-7, true, &top1_agrees);
            ok &= top1_agrees;
            ok &= exact("MTP warmup-vs-full next draft hidden",
                    hidden_rows(full, 1, width), hidden_rows(warm, 1, width));
        }
    }
    llama_free(warm);
    llama_free(full);
    return ok;
}

bool test_mtp_cuda_params_lifetime(const llama_model * model) {
    gpt_params target;
    target.moe_resident = -1;
    target.cuda_params = "offload-batch-size=16,mmq-id-size=24";
    common_params_speculative speculative;
    common_speculative_stage_params stage;
    stage.type = COMMON_SPECULATIVE_TYPE_MTP;
    stage.n_max = 1;
    speculative.stages.push_back(stage);

    if (!common_speculative_prepare_mtp_runtime(speculative, target, model, false)) {
        std::fprintf(stderr, "FAIL MTP CUDA option lifetime setup\n");
        return false;
    }
    auto staged = speculative.with_stage_overrides(stage);
    speculative = {};

    const auto * text = static_cast<const char *>(staged.cparams_dft.cuda_params);
    const bool ok = staged.cuda_params_dft && text &&
            *staged.cuda_params_dft == target.cuda_params && text == staged.cuda_params_dft->c_str();
    std::fprintf(stderr, "MTP CUDA option staged lifetime: %s (%s)\n",
            ok ? "PASS" : "FAIL", text ? text : "null");
    return ok;
}

std::vector<float> last_logits(llama_context * ctx, int32_t n_vocab) {
    float * p = llama_get_logits_ith(ctx, -1);
    if (!p) return {};
    return {p, p + n_vocab};
}

std::vector<float> hidden_rows(llama_context * ctx, int32_t rows, int32_t width) {
    std::vector<float> result(size_t(rows) * width);
    for (int32_t row = 0; row < rows; ++row) {
        // MTP retains every hidden row even when only the final row requested
        // vocabulary logits. Negative indices address that full hidden output.
        float * p = llama_get_embeddings_ith(ctx, row - rows);
        if (!p) return {};
        std::memcpy(result.data() + size_t(row) * width, p, size_t(width) * sizeof(float));
    }
    return result;
}

bool run_shape(llama_model * model, const std::vector<llama_token> & tokens,
        int32_t vocab, int32_t width, uint32_t ubatch, outputs & all, outputs & selected,
        bool state_roundtrip) {
    bool ok = true;
    auto * ctx = make_context(model, ubatch);
    if (!ctx) return false;
    if (!decode(ctx, tokens, true)) { llama_free(ctx); return false; }
    all.logits = last_logits(ctx, vocab);
    all.hidden = hidden_rows(ctx, (int32_t) tokens.size(), width);
    if (all.logits.size() != size_t(vocab) || all.hidden.size() != tokens.size() * size_t(width)) {
        std::fprintf(stderr, "FAIL ubatch%u full outputs: logits=%zu hidden=%zu expected=%zu,%zu\n",
                ubatch, all.logits.size(), all.hidden.size(), size_t(vocab), tokens.size() * size_t(width));
        llama_free(ctx);
        return false;
    }
    if (!finite(all.logits) || !finite(all.hidden)) {
        std::fprintf(stderr, "FAIL ubatch%u full outputs contain non-finite values\n", ubatch);
        llama_free(ctx);
        return false;
    }

    llama_kv_cache_clear(ctx);
    if (!decode(ctx, tokens, false)) { llama_free(ctx); return false; }
    selected.logits = last_logits(ctx, vocab);
    selected.hidden = hidden_rows(ctx, (int32_t) tokens.size(), width);
    ok &= compare_logits(("ubatch" + std::to_string(ubatch) + " full-vs-last logits").c_str(),
            all.logits, selected.logits, 1e-7, true);
    ok &= exact(("ubatch" + std::to_string(ubatch) + " full-vs-last hidden rows").c_str(),
            all.hidden, selected.hidden);

    if (state_roundtrip) {
        const size_t size = llama_state_get_size(ctx);
        std::vector<uint8_t> state(size);
        const size_t written = llama_state_get_data(ctx, state.data(), state.size());
        if (size == 0 || written != size) {
            std::fprintf(stderr, "FAIL state save: allocated=%zu written=%zu\n", size, written);
            llama_free(ctx);
            return false;
        }
        llama_free(ctx);
        ctx = make_context(model, ubatch);
        if (!ctx) return false;
        const size_t restored = llama_state_set_data(ctx, state.data(), written);
        if (restored != written) {
            std::fprintf(stderr, "FAIL state restore: read=%zu written=%zu\n", restored, written);
            llama_free(ctx);
            return false;
        }
        const auto restored_logits = last_logits(ctx, vocab);
        const auto restored_hidden = hidden_rows(ctx, (int32_t) tokens.size(), width);
        ok &= exact("fresh-context state selected logits", selected.logits, restored_logits);
        ok &= exact("fresh-context state all hidden rows", selected.hidden, restored_hidden);
    }
    llama_free(ctx);
    return ok;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2 || argc > 3 || (argc == 3 && std::string(argv[2]) != "--gpu")) {
        std::fprintf(stderr, "usage: %s MODEL.gguf [--gpu]\n"
                "  default: CPU model placement; --gpu: -ngl 999 -ncmoe 999 hybrid CUDA placement\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    const bool gpu = argc == 3;
    mp.n_gpu_layers = gpu ? 999 : 0;
    mp.ncmoe = gpu ? 999 : 0;
    mp.mtp = true;
    mp.moe_resident = true;
    mp.moe_resident_mtp = true;
    mp.use_mmap = true;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        std::fprintf(stderr, "FAIL could not load model: %s\n", argv[1]);
        llama_backend_free();
        return 3;
    }
    const int32_t vocab = llama_n_vocab(model);
    const int32_t width = (int32_t) llama_model_mtp_feature_width(model);
    std::fprintf(stderr, "mtp_package=%d nextn_layers=%d feature_width=%d n_embd=%d vocab=%d placement=%s\n",
            llama_model_mtp_package(model), llama_model_n_nextn_layer(model), width,
            llama_model_n_embd(model), vocab, gpu ? "hybrid-cuda" : "cpu");
    bool ok = test_mtp_cuda_params_lifetime(model);

    const std::string prompt = "Explain why measuring warm decoding should separate prompt processing from token generation. Give a short concrete method.";
    std::vector<llama_token> tokens(1024);
    int32_t n_tokens = llama_tokenize(model, prompt.data(), (int32_t) prompt.size(),
            tokens.data(), (int32_t) tokens.size(), true, true);
    if (n_tokens < 0) {
        tokens.resize(size_t(-n_tokens));
        n_tokens = llama_tokenize(model, prompt.data(), (int32_t) prompt.size(),
                tokens.data(), (int32_t) tokens.size(), true, true);
    }
    if (n_tokens < 7 || n_tokens > 32 || width <= 0 || vocab <= 0) {
        std::fprintf(stderr, "FAIL invalid test shape: tokens=%d width=%d vocab=%d\n", n_tokens, width, vocab);
        llama_free_model(model);
        llama_backend_free();
        return 4;
    }
    tokens.resize(size_t(n_tokens));
    std::fprintf(stderr, "prompt_tokens=%d n_batch=32 ubatches=3,32\n", n_tokens);

    outputs all3, selected3, all32, selected32;
    ok &= run_shape(model, tokens, vocab, width, 3, all3, selected3, true);
    ok &= run_shape(model, tokens, vocab, width, 32, all32, selected32, false);
    ok &= test_warmup_kv_equivalence(model, tokens, vocab, width);

    // This cross-shape comparison is diagnostic only: other backend kernels
    // can have small batch-arithmetic differences unrelated to output selection.
    compare_logits("diagnostic all-logits ubatch3-vs32", all3.logits, all32.logits,
            1e-7, false);
    report_diagnostic_delta("diagnostic hidden ubatch3-vs32", all3.hidden, all32.hidden);

    llama_free_model(model);
    llama_backend_free();
    std::fprintf(stderr, "MTP output selection regression: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
