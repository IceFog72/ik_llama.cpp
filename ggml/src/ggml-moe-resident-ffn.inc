// Hybrid expert residency and CPU/GPU execution inspired by FreeToken:
// https://arxiv.org/abs/2608.16157

// Scheduler-private complete-expert decode. Included after the resident-pool
// helpers so off/fixed and unsupported graphs keep their existing path.
static int ggml_backend_sched_moe_ffn_overlap_count(
        const ggml_backend_sched_split & next, const ggml_tensor * down) {
    if (next.n_inputs) return 0;
    int count = 0;
    for (; count < next.graph.n_nodes; ++count) {
        const auto * node = next.graph.nodes[count];
        // Never bypass another expert task or launch a consumer before the
        // CPU rows of DOWN have been uploaded. Stopping at the first direct
        // dependency also excludes all its descendants in topological order.
        if (node->op == GGML_OP_MOE_FUSED_UP_GATE || node->op == GGML_OP_MUL_MAT_ID ||
                node->view_src == down || node->view_src == down->src[1]) break;
        bool dependent = false;
        for (const auto * src : node->src)
            if (src && (src == down || src == down->src[1] ||
                    src->view_src == down || src->view_src == down->src[1])) dependent = true;
        if (dependent) break;
    }
    return count;
}

// A prefix normally follows DOWN in the allocation schedule. Moving it ahead
// of UP is legal only if its writes cannot clobber either projection's storage
// or inputs. Views do not write; tensor addresses include view offsets.
static bool ggml_backend_sched_moe_ffn_early_safe(const ggml_cgraph * graph,
        const ggml_tensor * up, const ggml_tensor * down) {
    auto intersects = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (!a || !b || !a->data || !b->data) return false;
        const uintptr_t x = reinterpret_cast<uintptr_t>(a->data);
        const uintptr_t y = reinterpret_cast<uintptr_t>(b->data);
        return x <= y ? y - x < ggml_nbytes(a) : x - y < ggml_nbytes(b);
    };
    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto * node = graph->nodes[i];
        if (ggml_is_view_op(node->op) || ggml_is_noop(node)) continue;
        if (intersects(node, up) || intersects(node, down)) return false;
        for (const auto * input : up->src) if (intersects(node, input)) return false;
        for (const auto * input : down->src) if (intersects(node, input)) return false;
    }
    return true;
}

static bool ggml_backend_sched_moe_ffn_node(ggml_backend_sched_t sched, const ggml_tensor * node) {
    return sched->moe_ffn &&
            sched->moe_ffn->graph_tasks.find(node) != sched->moe_ffn->graph_tasks.end();
}

static void ggml_backend_sched_moe_ffn_bind(ggml_tensor & t, ggml_backend_buffer_t buffer) {
    t.buffer = buffer;
    t.data = ggml_backend_buffer_get_base(buffer);
    t.view_src = nullptr;
    t.view_offs = 0;
    t.extra = nullptr;
}

static bool ggml_backend_sched_moe_ffn_scratch(ggml_backend_sched_t sched,
        const ggml_tensor * up, const ggml_tensor * down) {
#ifdef GGML_USE_CUDA
    auto & f = *sched->moe_ffn;
    f.wait_io();
    const auto host = ggml_backend_cuda_host_buffer_type();
    const auto device = sched->bufts[0];
    if (!f.completion) f.completion = ggml_backend_event_new(sched->backends[0]);
    if ((f.options & GGML_MOE_RESIDENT_EVENTS) && !f.router_event)
        f.router_event = ggml_backend_event_new(sched->backends[0]);
    return f.completion && (!(f.options & GGML_MOE_RESIDENT_EVENTS) || f.router_event) &&
        ggml_backend_sched_moe_decode_buffer(f.activation, host, ggml_nbytes(up->src[2])) &&
        ggml_backend_sched_moe_decode_buffer(f.intermediate, host, ggml_nbytes(up)) &&
        ggml_backend_sched_moe_decode_buffer(f.output, host, ggml_nbytes(down)) &&
        ggml_backend_sched_moe_decode_buffer(f.ids, host, 2 * ggml_nbytes(up->src[3])) &&
        ggml_backend_sched_moe_decode_buffer(f.device_ids, device, ggml_nbytes(up->src[3])) &&
        ggml_backend_sched_moe_decode_buffer(f.device_cpu, device, ggml_nbytes(down));
#else
    GGML_UNUSED(sched); GGML_UNUSED(up); GGML_UNUSED(down);
    return false;
#endif
}

static void ggml_backend_sched_moe_ffn_scan(ggml_backend_sched_t sched, const ggml_cgraph * graph) {
    if (sched->moe_ffn) {
        sched->moe_ffn->wait_io();
        sched->moe_ffn->graph_tasks.clear();
    }
auto note = [sched](int why) { ++sched->moe_ffn_reject_n[why]; };

#ifdef GGML_USE_CUDA
    if (sched->moe_resident_slots >= 0 || sched->n_backends != 2 || sched->n_copies != 1 ||
            sched->callback_eval || sched->split_mode_graph || !ggml_backend_is_cuda(sched->backends[0]) ||
            !ggml_backend_is_cpu(sched->backends[1]) ||
            !ggml_backend_sched_moe_resident_requested(sched, sched->backends[0]) ||
            (sched->moe_ffn && sched->moe_ffn->disabled)) {
        note(sched->MOE_FFN_R_GUARD);
        return;
    }
    std::unordered_map<const ggml_tensor *, int> uses;
    std::set<int> repeated_layers;
    for (int i = 0; i < graph->n_nodes; ++i)
        for (auto * src : graph->nodes[i]->src) if (src) ++uses[src];
    for (int i = 0; i + 1 < graph->n_nodes; ++i) {
        auto * up = graph->nodes[i], * down = graph->nodes[i + 1];
        if (up->op != GGML_OP_MOE_FUSED_UP_GATE) continue;
        ++sched->moe_ffn_candidates;
        if (down->op != GGML_OP_MUL_MAT_ID || down->src[1] != up || down->src[2] != up->src[3]) {
            note(sched->MOE_FFN_R_OP_NOT_PAIR); continue;
        }
        if (uses[up] != 1 || (up->flags & GGML_TENSOR_FLAG_OUTPUT) || up->src[4] || up->src[5]) {
            note(sched->MOE_FFN_R_OP_WIRING); continue;
        }
        if (up->type != GGML_TYPE_F32 || down->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(up) || !ggml_is_contiguous(down)) {
            note(sched->MOE_FFN_R_OP_LAYOUT); continue;
        }
        if ((tensor_backend_id(up) >= 0 && tensor_backend_id(up) != 0) ||
                (tensor_backend_id(down) >= 0 && tensor_backend_id(down) != 0)) { note(sched->MOE_FFN_R_PLACEMENT); continue; }
        auto * act = up->src[2], * ids = up->src[3];
        if (!act || !ids) { note(sched->MOE_FFN_R_ACT_IDS_NULL); continue; }
        if (act->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
            note(sched->MOE_FFN_R_ACT_IDS_DTYPE); continue;
        }
        // Single-token decode is the baseline. Multi-token verification
        // changes expert dispatch and must be explicitly selected.
        const int max_tokens = (sched->moe_resident_options & GGML_MOE_RESIDENT_VERIFICATION) ? 16 : 1;
        if (act->ne[2] < 1 || act->ne[2] > max_tokens || act->ne[3] != 1) { note(sched->MOE_FFN_R_ACT_BATCH); continue; }
        if (ids->ne[1] != act->ne[2] || ids->ne[2] != 1 || ids->ne[3] != 1) {
            note(sched->MOE_FFN_R_IDS_BATCH); continue;
        }
        if (ids->ne[0] != sched->moe_resident_n_expert_used || ids->ne[0] <= 0) {
            note(sched->MOE_FFN_R_IDS_WIDTH); continue;
        }
        if (!ggml_is_contiguous(act) || !ggml_is_contiguous(ids)) {
            note(sched->MOE_FFN_R_ACT_IDS_LAYOUT); continue;
        }
        ggml_tensor * banks[] = {up->src[0], up->src[1], down->src[0]};
        int layer = -1;
        bool supported = true;
        for (int b = 0; b < 3; ++b) {
            auto * bank = banks[b];
            if (!bank && b == 1) continue;
            int bank_layer = -1;
            if (!bank) { note(sched->MOE_FFN_R_BANK_NULL); supported = false; break; }
            if (!bank->buffer || !ggml_backend_buffer_is_host(bank->buffer)) {
                note(sched->MOE_FFN_R_BANK_NOT_HOST); supported = false; break;
            }
            if (ggml_backend_buffer_get_usage(bank->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                note(sched->MOE_FFN_R_BANK_USAGE); supported = false; break;
            }
            if (!ggml_is_quantized(bank->type)) { note(sched->MOE_FFN_R_BANK_UNQUANT); supported = false; break; }
            if (!ggml_is_contiguous(bank)) { note(sched->MOE_FFN_R_BANK_LAYOUT); supported = false; break; }
            if (bank->ne[2] != sched->moe_resident_n_expert || bank->ne[3] != 1) {
                note(sched->MOE_FFN_R_BANK_WIDTH); supported = false; break;
            }
            if (!ggml_backend_sched_moe_parse_layer_id(bank, sched->moe_resident_layers, bank_layer) ||
                    (layer >= 0 && layer != bank_layer)) {
                note(sched->MOE_FFN_R_BANK_LAYER_ID); supported = false; break;
            }
            layer = bank_layer;
        }
        if (!supported) continue;
        if (!ggml_backend_supports_op(sched->backends[0], up) ||
                !ggml_backend_supports_op(sched->backends[0], down) ||
                !ggml_backend_supports_op(sched->backends[1], up) ||
                !ggml_backend_supports_op(sched->backends[1], down)) {
            note(sched->MOE_FFN_R_UNSUPPORTED); continue;
        }
        ++sched->moe_ffn_qualified_events;
        if (sched->moe_ffn_qualified_layer.empty()) {
            // Only indexable layers exist; a dense layer has no expert bank and
            // must not be reported as missing.
            sched->moe_ffn_qualified_layer.resize(size_t(sched->moe_resident_layers), 0);
        }
        if (layer >= 0 && size_t(layer) < sched->moe_ffn_qualified_layer.size()) {
            if (!sched->moe_ffn_qualified_layer[size_t(layer)]++) {
                ++sched->moe_ffn_qualified_layers;
            }
        }
        if (!sched->moe_ffn) {
            sched->moe_ffn = new ggml_backend_sched_moe_ffn;
            auto & created = *sched->moe_ffn;
            created.profile_prior = sched->moe_resident_profile_prior;
            created.profile_save = sched->moe_resident_profile_save;
            created.profile_experts = sched->moe_resident_n_expert;
            if (!created.profile_prior.empty() || !created.profile_save.empty())
                created.profile_uses.assign(size_t(sched->moe_resident_layers) * size_t(sched->moe_resident_n_expert), 0);
        }
        auto & f = *sched->moe_ffn;
        f.options = sched->moe_resident_options;
        if (repeated_layers.count(layer)) { note(sched->MOE_FFN_R_REPEATED); continue; }
        // Graph arenas reuse addresses between shapes. An old descriptor's
        // UP address may now belong to ANOTHER layer; only its own map entry
        // proves this layer was already registered in the current scan.
        if (size_t(layer) < f.tasks.size() && f.tasks[layer] &&
                f.graph_tasks.count(f.tasks[layer]->up) &&
                f.graph_tasks.at(f.tasks[layer]->up) == f.tasks[layer].get()) {
            f.graph_tasks.erase(f.tasks[layer]->up); f.graph_tasks.erase(f.tasks[layer]->down);
            repeated_layers.insert(layer); note(sched->MOE_FFN_R_REPEATED); continue;
        }
        ggml_backend_sched_moe_ffn::group layout;
        for (int b = 0; b < 3; ++b) {
            if (!banks[b]) continue;
            const size_t bytes = banks[b]->nb[2];
            if (bytes > SIZE_MAX - 1024) { supported = false; break; }
            layout.banks[b] = {true, banks[b]->type, banks[b]->ne[0], banks[b]->ne[1], bytes};
            layout.strides[b] = (bytes + 1023) / 512 * 512;
        }
        if (!supported) continue;
        // The fused CUDA operator uses a common expert stride for UP/GATE.
        if (banks[1]) layout.strides[0] = layout.strides[1] = std::max(layout.strides[0], layout.strides[1]);
        size_t group = 0;
        if (sched->moe_resident_grouping) {
            for (; group < f.groups.size(); ++group) {
                bool same = true;
                for (int b = 0; b < 3; ++b) {
                    const auto & a = layout.banks[b]; const auto & old = f.groups[group].banks[b];
                    same = same && a.present == old.present && a.type == old.type &&
                            a.columns == old.columns && a.rows == old.rows && a.bytes == old.bytes;
                }
                if (same) break;
            }
            const bool new_group = group == f.groups.size();
            const bool changed = new_group || size_t(layer) >= f.tasks.size() || !f.tasks[layer] || f.tasks[layer]->group != group;
            if (changed && f.cache) {
                ggml_backend_sched_synchronize(sched);
                f.wait_io();
                f.clear_cache();
            }
            if (new_group) f.groups.push_back(std::move(layout));
        } else {
            // Preserve the original shared pool: each projection retains its
            // largest observed stride, with one mapping across all layers.
            if (f.groups.empty()) f.groups.emplace_back();
            auto & shared = f.groups[0];
            bool changed = false;
            for (int b = 0; b < 3; ++b) {
                if (layout.strides[b] > shared.strides[b]) {
                    shared.strides[b] = layout.strides[b]; changed = true;
                }
            }
            if (banks[1]) {
                const size_t stride = std::max(shared.strides[0], shared.strides[1]);
                changed = changed || shared.strides[0] != stride || shared.strides[1] != stride;
                shared.strides[0] = shared.strides[1] = stride;
            }
            if (changed && f.cache) {
                ggml_backend_sched_synchronize(sched);
                f.wait_io();
                f.clear_cache();
            }
        }
        if (!ggml_backend_sched_moe_ffn_scratch(sched, up, down)) { note(sched->MOE_FFN_R_SCRATCH); continue; }
        if (size_t(layer) >= f.tasks.size()) f.tasks.resize(size_t(layer) + 1);
        if (!f.tasks[layer]) f.tasks[layer] = std::make_unique<ggml_backend_sched_moe_ffn::task>();
        auto & t = *f.tasks[layer];
        t.layer = layer; t.group = group; t.up = up; t.down = down;
        for (int b = 0; b < 3; ++b) {
            const void * data = banks[b] ? banks[b]->data : nullptr;
            if (t.banks[b] != banks[b] || t.usage_data[b] != data) {
                t.expert_usage.clear();
                t.usage_epoch = 0;
            }
            t.banks[b] = banks[b]; t.usage_data[b] = data;
        }
        f.graph_tasks[up] = &t; f.graph_tasks[down] = &t;
    }
#else
    GGML_UNUSED(sched); GGML_UNUSED(graph);
#endif
}

// Preload before the first resident decode; subsequent hits read these same
// slots directly. Use the established bank geometry and a single aggregate cap.
static void ggml_backend_sched_moe_ffn_preload(ggml_backend_sched_t sched, ggml_backend_t gpu) {
    auto & f = *sched->moe_ffn;
    if (!f.cache || f.profile_selected.empty()) return;
    std::vector<size_t> next(f.groups.size(), 0);
    uint64_t uploaded = 0;
    for (const auto & candidate : f.profile_selected) {
        const auto & t = *f.tasks[candidate.layer];
        auto & g = f.groups[candidate.group];
        const size_t position = next[candidate.group]++;
        auto & slot = g.slots[position];
        for (int b = 0; b < 3; ++b) {
            auto * bank = t.banks[b];
            if (!bank) continue;
            ggml_moe_prefetch_wait(bank);
            ggml_tensor destination = *bank;
            destination.ne[2] = int64_t(g.slots.size());
            destination.nb[2] = g.strides[b];
            destination.nb[3] = g.strides[b] * g.slots.size();
            ggml_backend_sched_moe_ffn_bind(destination, f.cache);
            destination.data = static_cast<uint8_t *>(destination.data) + g.offsets[b];
            ggml_backend_tensor_set_async(gpu, &destination,
                    static_cast<const uint8_t *>(bank->data) + size_t(candidate.expert) * bank->nb[2],
                    position * g.strides[b], bank->nb[2]);
            f.host_bytes += bank->nb[2];
            slot.banks[b] = bank; slot.data[b] = bank->data;
        }
        slot.layer = candidate.layer; slot.expert = candidate.expert; slot.used = 0;
        g.slot_index[(uint64_t(candidate.layer) << 32) | uint32_t(candidate.expert)] = int(position);
        ++f.fills; ++uploaded;
    }
    ggml_backend_synchronize(gpu); // publish the initialized cache before use
    f.profile_preloaded += uploaded;
    fprintf(stderr, "ggml_backend_sched: resident profile preloaded=%llu experts allocated=%zu MiB cap-budget=%zu MiB\n",
            (unsigned long long)uploaded, f.allocation_bytes / (1024 * 1024), f.budget_bytes / (1024 * 1024));
}

static bool ggml_backend_sched_moe_ffn_cache(ggml_backend_sched_t sched, ggml_backend_t gpu) {
#ifdef GGML_USE_CUDA
    auto & f = *sched->moe_ffn;
    if (f.cache) return true;
    if (f.disabled) return false;
    const char * policy = getenv("GGML_MOE_RESIDENT_POLICY");
    if (sched->moe_resident_cache_policy != GGML_MOE_RESIDENT_CACHE_ENV) {
        policy = sched->moe_resident_cache_policy == GGML_MOE_RESIDENT_CACHE_BACKGROUND ? "background" :
                sched->moe_resident_cache_policy == GGML_MOE_RESIDENT_CACHE_ADAPTIVE ? "adaptive" : "lru";
    }
    f.background_policy = policy && strcmp(policy, "background") == 0;
    f.adaptive_policy = policy && (strcmp(policy, "adaptive") == 0 || f.background_policy);
    if (policy && strcmp(policy, "lru") != 0 && strcmp(policy, "adaptive") != 0 && !f.background_policy) {
        fprintf(stderr, "ggml_backend_sched: unknown GGML_MOE_RESIDENT_POLICY=%s; using lru\n", policy);
    }
    ggml_backend_synchronize(gpu);
    // Release legacy bank caches at a safe point before measuring actual free
    // memory. Their staging allocations belong to gallocr and remain valid.
    auto & pools = sched->moe_resident[0];
    for (int p = 0; p < pools.n_pools; ++p)
        ggml_backend_sched_moe_resident_clear_storage(&pools.pools[p], &sched->moe_resident_budget[0]);
    size_t free_bytes = 0, total_bytes = 0;
    ggml_backend_cuda_get_device_memory(ggml_backend_cuda_get_device(gpu), &free_bytes, &total_bytes);
    // CUDA library handles/workspaces and speculative contexts may allocate
    // after this cache. Keep the same minimum headroom as PolyStrata instead
    // of consuming memory needed by the first real prompt.
    f.reserve_bytes = std::max<size_t>(512 * 1024 * 1024, free_bytes / 8);
    f.budget_bytes = ggml_backend_sched_moe_resident_cap_budget(sched,
            free_bytes > f.reserve_bytes ? free_bytes - f.reserve_bytes : 0);
    f.disabled = !f.plan_cache(f.budget_bytes, sched->moe_resident_n_expert_used, sched->moe_resident_n_expert,
            sched->moe_resident_grouping ? 0 : size_t(sched->moe_resident_layers));
    if (!f.disabled) {
        f.cache = ggml_backend_buft_alloc_buffer(sched->bufts[0], f.allocation_bytes);
        if (f.cache) ggml_backend_buffer_clear(f.cache, 0);
        else f.disabled = true;
    }
    if (f.disabled) f.clear_cache();
    if (f.cache) ggml_backend_sched_moe_ffn_preload(sched, gpu);
    if (f.background_policy && f.cache) {
        size_t staging_bytes = 0;
        for (const auto & g : f.groups) {
            size_t bytes = 0;
            for (size_t stride : g.strides) bytes += stride;
            staging_bytes = std::max(staging_bytes, bytes);
        }
        if (!f.upload_backend) f.upload_backend = ggml_backend_cuda_init(ggml_backend_cuda_get_device(gpu), nullptr, nullptr);
        if (!f.upload_backend || !ggml_backend_sched_moe_decode_buffer(f.upload_staging,
                ggml_backend_cuda_host_buffer_type(), staging_bytes)) {
            fprintf(stderr, "ggml_backend_sched: background promotion unavailable; using adaptive\n");
            f.background_policy = false;
        }
    }
    for (size_t i = 0; i < f.groups.size(); ++i) if (!f.groups[i].slots.empty()) {
        const auto & g = f.groups[i];
        fprintf(stderr, "ggml_backend_sched: moe-resident layout=%zu expert_bytes=%zu slots=%zu\n",
                i, g.strides[0] + g.strides[1] + g.strides[2], g.slots.size());
    }
    fprintf(stderr, "ggml_backend_sched: moe-resident complete cache free_before_reserve=%zu MiB budget=%zu MiB reserve=%zu MiB slots=%zu allocated=%zu MiB policy=%s%s\n",
            free_bytes / (1024 * 1024), f.budget_bytes / (1024 * 1024), f.reserve_bytes / (1024 * 1024),
            f.slot_count(), f.allocation_bytes / (1024 * 1024), f.background_policy ? "background" : f.adaptive_policy ? "adaptive" : "lru",
            f.disabled ? " CPU fallback" : "");
    if (f.disabled) {
        // The allocated pair remains valid because the host banks are still its
        // source of truth. Compute it fully on CPU, then rebuild fresh graphs.
        sched->moe_resident_replan_required = true;
        for (int l = 0; l < sched->moe_resident_hybrid_layers; ++l)
            ggml_backend_sched_moe_resident_hybrid_set_layer(sched, l, false);
    }
    GGML_UNUSED(total_bytes);
    return f.cache != nullptr;
#else
    GGML_UNUSED(sched); GGML_UNUSED(gpu);
    return false;
#endif
}

static bool ggml_backend_sched_moe_ffn_match(const ggml_backend_sched_moe_ffn::slot & slot,
        const ggml_backend_sched_moe_ffn::task & t, int expert) {
    if (slot.layer != t.layer || slot.expert != expert) return false;
    for (int b = 0; b < 3; ++b)
        if (slot.banks[b] != t.banks[b] || slot.data[b] != (t.banks[b] ? t.banks[b]->data : nullptr)) return false;
    return true;
}

static ggml_backend_sched_moe_ffn::timing & ggml_backend_sched_moe_ffn_timing(
        ggml_backend_sched_moe_ffn & f, const ggml_backend_sched_moe_ffn::task & t, int top_k) {
    for (auto & m : f.timings) {
        bool same = m.columns == t.banks[0]->ne[0] && m.rows == t.banks[0]->ne[1] &&
                m.tokens == t.up->src[3]->ne[1] &&
                std::memcmp(m.params, t.up->op_params, sizeof(m.params)) == 0;
        for (int b = 0; b < 3; ++b)
            same = same && m.types[b] == (t.banks[b] ? t.banks[b]->type : GGML_TYPE_COUNT);
        if (same && m.misses.size() == size_t(top_k + 1)) return m;
    }
    f.timings.emplace_back();
    auto & m = f.timings.back();
    m.columns = t.banks[0]->ne[0]; m.rows = t.banks[0]->ne[1];
    m.tokens = t.up->src[3]->ne[1];
    for (int b = 0; b < 3; ++b) m.types[b] = t.banks[b] ? t.banks[b]->type : GGML_TYPE_COUNT;
    std::memcpy(m.params, t.up->op_params, sizeof(m.params));
    m.misses.resize(size_t(top_k + 1));
    for (int misses = 0; misses <= top_k; ++misses) m.misses[misses].resize(size_t(misses + 1));
    return m;
}

static void ggml_backend_sched_moe_ffn_promote(ggml_backend_sched_moe_ffn & f,
        const ggml_backend_sched_moe_ffn::task & t, const std::vector<int> & experts,
        const std::vector<int> & missing, const std::vector<int> & positions) {
    if (missing.empty() || !f.promotion_available()) return;
    auto & g = f.groups[t.group];
    int victim = -1;
    long double weakest = 0;
    const bool profiled = !f.profile_prior.empty();
    for (size_t s = 0; s < g.slots.size(); ++s) {
        const auto & slot = g.slots[s];
        if (slot.layer == ggml_backend_sched_moe_ffn::slot::loading_layer ||
                std::find(positions.begin(), positions.end(), int(s)) != positions.end()) continue;
        // Every slot in this layout has the same byte cost. Comparing counts
        // here is equivalent to comparing global-plan use per byte.
        const long double score = profiled ? f.profile_score(slot.layer, slot.expert) :
                slot.layer >= 0 && size_t(slot.layer) < f.tasks.size() && f.tasks[slot.layer]
                    ? f.tasks[slot.layer]->score(slot.expert) : 0;
        const bool empty_first = victim >= 0 && slot.layer < 0 && g.slots[victim].layer >= 0;
        const bool same_kind = victim >= 0 && (slot.layer >= 0) == (g.slots[victim].layer >= 0);
        const bool weaker = victim >= 0 && (score < weakest ||
                (score == weakest && slot.used < g.slots[victim].used));
        if (victim < 0 || empty_first || (same_kind && weaker)) {
            victim = int(s); weakest = score;
        }
    }
    if (victim < 0) return;
    // Misses are ranked by the same score as victims. Reject admission before
    // removing the old resident; unchanged hot experts incur no upload.
    const int expert = experts[missing.front()];
    auto & slot = g.slots[victim];
    if (slot.layer >= 0) {
        if (profiled) {
            if (f.profile_score(t.layer, expert) <= weakest) return;
        } else if (t.score(expert) < 2.0L * weakest + 2.0L) return;
    }
    ggml_backend_sched_moe_ffn::promotion p;
    p.group = t.group; p.position = victim; p.layer = t.layer; p.expert = expert;
    for (int b = 0; b < 3; ++b) {
        auto * bank = t.banks[b];
        if (!bank) continue;
        p.banks[b] = bank; p.data[b] = bank->data;
        p.bytes[b] = bank->nb[2]; p.offsets[b] = size_t(victim) * g.strides[b];
        p.sources[b] = static_cast<const uint8_t *>(bank->data) + size_t(expert) * bank->nb[2];
        p.destinations[b] = *bank;
        p.destinations[b].ne[2] = int64_t(g.slots.size());
        p.destinations[b].nb[2] = g.strides[b];
        p.destinations[b].nb[3] = g.strides[b] * g.slots.size();
        ggml_backend_sched_moe_ffn_bind(p.destinations[b], f.cache);
        p.destinations[b].data = static_cast<uint8_t *>(p.destinations[b].data) + g.offsets[b];
    }
    if (slot.layer >= 0) {
        g.slot_index.erase((uint64_t(slot.layer) << 32) | uint32_t(slot.expert));
        ++f.evictions;
    }
    slot = {}; slot.layer = ggml_backend_sched_moe_ffn::slot::loading_layer;
    f.submit_promotion(p);
}

static ggml_status ggml_backend_sched_moe_ffn_compute(ggml_backend_sched_t sched,
        ggml_backend_sched_moe_ffn::task & t, ggml_backend_t gpu, ggml_cgraph * overlap) {
    auto & f = *sched->moe_ffn;
    const bool cache = ggml_backend_sched_moe_ffn_cache(sched, gpu);
    auto & g = f.groups[t.group];
    const int k = int(t.up->src[3]->ne[0]);
    const int tokens = int(t.up->src[3]->ne[1]);
    const int routes = k * tokens;
    t.host_act = *t.up->src[2]; t.host_ids = *t.up->src[3];
    t.host_up = *t.up; t.host_down = *t.down;
    ggml_backend_sched_moe_ffn_bind(t.host_act, f.activation);
    ggml_backend_sched_moe_ffn_bind(t.host_ids, f.ids);
    ggml_backend_sched_moe_ffn_bind(t.host_up, f.intermediate);
    ggml_backend_sched_moe_ffn_bind(t.host_down, f.output);
    t.host_up.src[0] = t.banks[0]; t.host_up.src[1] = t.banks[1];
    t.host_up.src[2] = &t.host_act; t.host_up.src[3] = &t.host_ids;
    t.host_down.src[0] = t.banks[2]; t.host_down.src[1] = &t.host_up; t.host_down.src[2] = &t.host_ids;
    t.host_nodes[0] = &t.host_up; t.host_nodes[1] = &t.host_down;
    t.host_graph = {}; t.host_graph.nodes = t.host_nodes; t.host_graph.n_nodes = 2;
    // Routing and activations share one device wait. There is no intermediate
    // CPU→GPU→CPU transfer between the two expert projections.
    ggml_backend_tensor_get_async(gpu, t.up->src[3], t.host_ids.data, 0, ggml_nbytes(&t.host_ids));
    ggml_backend_tensor_get_async(gpu, t.up->src[2], t.host_act.data, 0, ggml_nbytes(&t.host_act));
    if (f.options & GGML_MOE_RESIDENT_EVENTS) {
        // The event fences routing and activation D2H, not unrelated work
        // submitted behind it. An alias-safe shared branch can run meanwhile.
        ggml_backend_event_record(f.router_event);
        if (overlap && overlap->n_nodes && ggml_backend_sched_moe_ffn_early_safe(overlap, t.up, t.down)) {
            const auto status = ggml_backend_graph_compute_async(gpu, overlap);
            if (status != GGML_STATUS_SUCCESS) { ggml_backend_synchronize(gpu); return status; }
            f.overlap_nodes += overlap->n_nodes;
            f.early_overlap_nodes += overlap->n_nodes;
            overlap = nullptr;
        }
        ggml_backend_event_synchronize(f.router_event);
        ++f.router_waits;
    } else {
        ggml_backend_synchronize(gpu);
    }
    f.pending = false; // This wait also completed the prior result upload.
    f.poll_promotion();
    auto * original_ids = static_cast<int32_t *>(t.host_ids.data);
    if (!f.profile_uses.empty()) {
        for (int row = 0; row < routes; ++row) {
            const int expert = original_ids[row];
            if (expert < 0 || expert >= f.profile_experts) continue;
            auto & count = f.profile_uses[size_t(t.layer) * size_t(f.profile_experts) + size_t(expert)];
            if (count < uint64_t(LLONG_MAX)) ++count;
        }
    }
    f.cpu_ids.assign(original_ids, original_ids + routes);
    f.gpu_ids.assign(size_t(routes), -1);
    std::vector<int> experts, positions, missing;
    for (int row = 0; row < routes; ++row) {
        const int expert = original_ids[row];
        if (expert < 0 || expert >= sched->moe_resident_n_expert) {
            f.cpu_ids[row] = -1; continue;
        }
        if (std::find(experts.begin(), experts.end(), expert) != experts.end()) continue;
        experts.push_back(expert);
        int position = -1;
        if (cache) {
            const uint64_t key = (uint64_t(t.layer) << 32) | uint32_t(expert);
            const auto found = g.slot_index.find(key);
            if (found != g.slot_index.end()) {
                auto & slot = g.slots[found->second];
                if (ggml_backend_sched_moe_ffn_match(slot, t, expert)) position = found->second;
                else { slot = {}; g.slot_index.erase(found); }
            }
        }
        positions.push_back(position);
        if (position < 0) missing.push_back(int(experts.size() - 1));
        else ++f.hits;
    }
    // Frequency guides replacement, but every synchronous GPU upload stays
    // resident. Rejecting admission after overwriting a slot loses both the
    // previous resident and the newly uploaded expert on the next visit.
    const bool adaptive = f.adaptive_policy && cache && (f.background_policy || g.slots.size() >= 2 * size_t(k));
    std::vector<float> scores;
    if (adaptive) {
        if (f.profile_prior.empty()) {
            scores.resize(experts.size());
            if (tokens == 1) t.observe(experts, size_t(sched->moe_resident_n_expert));
            else for (int token = 0; token < tokens; ++token) {
                std::vector<int> selected;
                for (int row = token * k; row < (token + 1) * k; ++row) {
                    const int expert = original_ids[row];
                    if (expert >= 0 && expert < sched->moe_resident_n_expert &&
                            std::find(selected.begin(), selected.end(), expert) == selected.end()) selected.push_back(expert);
                }
                t.observe(selected, size_t(sched->moe_resident_n_expert));
            }
            for (size_t i = 0; i < experts.size(); ++i) scores[i] = t.score(experts[i]);
        }
        // A profile uses cumulative route counts already recorded above;
        // otherwise use the preceding recent-frequency admission policy.
        std::stable_sort(missing.begin(), missing.end(), [&](int a, int b) {
            if (!f.profile_prior.empty())
                return f.profile_score(t.layer, experts[a]) > f.profile_score(t.layer, experts[b]);
            return scores[a] > scores[b];
        });
    }
    auto & timing = ggml_backend_sched_moe_ffn_timing(f, t, routes);
    const int m = int(missing.size());
    const int first = sched->moe_resident_zero_fill ? 0 : 1;
    // A cold verification-only workload must populate the cache too. Bound
    // uploads by the routed working set and by slots not read by this window;
    // batch hits can cover more slots than a single token's top_k.
    const size_t resident_hits = size_t(std::count_if(positions.begin(), positions.end(), [](int p) { return p >= 0; }));
    const int max_q = cache ? int(std::min({size_t(m), size_t(k), g.slots.size() - resident_hits})) : 0;
    int q = max_q ? first : 0;
    bool probe = false;
    if (cache && m && max_q && !f.background_policy) {
        auto & samples = timing.misses[m];
        // Profile the real concurrent, complete-FFN path. Three observations per
        // candidate reject single hot-kernel/transfer measurements. Later probes
        // revisit the policy under changed host load without changing outputs.
        // Zero GPU misses keeps existing hits and computes every miss on CPU.
        for (int candidate = first; candidate <= max_q; ++candidate) {
            if (samples[candidate].count < 3) { q = candidate; probe = true; break; }
        }
        if (!probe) {
            for (int candidate = first + 1; candidate <= max_q; ++candidate)
                if (samples[candidate].us < samples[q].us) q = candidate;
            if (++timing.visits % 256 == 0) {
                q = sched->moe_resident_zero_fill
                        ? int((timing.visits / 256 - 1) % size_t(max_q + 1))
                        : 1 + int((timing.visits / 256) % size_t(max_q));
                probe = true;
            }
        }
    }
    if (f.background_policy) q = 0;
    // Protect every current hit before choosing distinct upload destinations.
    std::vector<bool> protected_slots(g.slots.size(), false);
    for (int position : positions) if (position >= 0) protected_slots[position] = true;
    std::vector<int> uploaded, victims;
    if (q) {
        for (size_t s = 0; s < g.slots.size(); ++s)
            if (!protected_slots[s] && g.slots[s].layer != ggml_backend_sched_moe_ffn::slot::loading_layer)
                victims.push_back(int(s));
        GGML_ASSERT(victims.size() >= size_t(q));
        // Decay once per victim, rather than in every sort comparison.
        std::vector<float> victim_scores;
        if (adaptive && f.profile_prior.empty()) {
            victim_scores.resize(g.slots.size(), 0);
            for (int position : victims) {
                const auto & slot = g.slots[position];
                if (slot.layer >= 0 && size_t(slot.layer) < f.tasks.size() && f.tasks[slot.layer])
                    victim_scores[position] = f.tasks[slot.layer]->score(slot.expert);
            }
        }
        std::partial_sort(victims.begin(), victims.begin() + q, victims.end(), [&](int a, int b) {
            const auto & sa = g.slots[a]; const auto & sb = g.slots[b];
            if ((sa.layer < 0) != (sb.layer < 0)) return sa.layer < 0;
            if (adaptive && !f.profile_prior.empty()) {
                if (f.profile_score(sa.layer, sa.expert) != f.profile_score(sb.layer, sb.expert))
                    return f.profile_score(sa.layer, sa.expert) < f.profile_score(sb.layer, sb.expert);
            } else if (adaptive && victim_scores[a] != victim_scores[b]) return victim_scores[a] < victim_scores[b];
            return sa.used == sb.used ? a < b : sa.used < sb.used;
        });
        for (int j = 0; j < q; ++j) {
            const int index = missing[j], position = victims[j];
            positions[index] = position; uploaded.push_back(index);
        }
    }
    size_t cpu_count = 0, gpu_count = 0;
    for (int row = 0; row < routes; ++row) {
        const auto found = std::find(experts.begin(), experts.end(), original_ids[row]);
        const int position = found == experts.end() ? -1 : positions[size_t(found - experts.begin())];
        if (position >= 0) { f.gpu_ids[row] = position; f.cpu_ids[row] = -1; ++gpu_count; }
        else if (f.cpu_ids[row] >= 0) ++cpu_count;
    }
    t.route_gpu = f.gpu_ids;
    // The second half of pinned ID scratch is the stable DMA source for GPU
    // IDs. The first half belongs exclusively to the CPU worker.
    auto * pinned_gpu_ids = original_ids + routes;
    if (m && ggml_moe_prefetch_enabled()) {
        // Routing is host-visible now. Warm only misses (CPU work and GPU
        // uploads), excluding resident hits that never read host weights.
        // This scratch is not in use yet; restore the CPU mask before submit.
        for (int row = 0; row < routes; ++row) {
            const int expert = original_ids[row];
            if (std::none_of(missing.begin(), missing.end(), [&](int index) { return experts[index] == expert; }))
                original_ids[row] = -1;
        }
        ggml_moe_prefetch_node(&t.host_up);
        ggml_moe_prefetch_node(&t.host_down);
    }
    std::memcpy(original_ids, f.cpu_ids.data(), size_t(routes) * sizeof(int32_t));
    std::memcpy(pinned_gpu_ids, f.gpu_ids.data(), size_t(routes) * sizeof(int32_t));
    f.cpu = sched->backends[1];
    const int64_t started = ggml_time_us();
    if ((cpu_count || !gpu_count) && !(f.options & GGML_MOE_RESIDENT_GPU_DISPATCH)) {
        const auto status = f.submit(t);
        if (status != GGML_STATUS_SUCCESS) { ggml_backend_synchronize(gpu); return status; }
    }
    const bool dispatch = (f.options & GGML_MOE_RESIDENT_GPU_DISPATCH) != 0;
    const auto launch_gpu = [&]() -> ggml_status {
        for (int index : uploaded) {
            auto & slot = g.slots[positions[index]];
            if (slot.layer >= 0) {
                ++f.evictions;
                g.slot_index.erase((uint64_t(slot.layer) << 32) | uint32_t(slot.expert));
            }
            for (int b = 0; b < 3; ++b) {
                auto * bank = t.banks[b];
                if (!bank) { slot.banks[b] = nullptr; slot.data[b] = nullptr; continue; }
                ggml_moe_prefetch_wait(bank);
                ggml_tensor destination = *bank;
                destination.ne[2] = int64_t(g.slots.size());
                destination.nb[2] = g.strides[b]; destination.nb[3] = destination.nb[2] * g.slots.size();
                ggml_backend_sched_moe_ffn_bind(destination, f.cache);
                destination.data = static_cast<uint8_t *>(destination.data) + g.offsets[b];
                const size_t offset = size_t(positions[index]) * g.strides[b];
                ggml_backend_tensor_set_async(gpu, &destination,
                        static_cast<const uint8_t *>(bank->data) + size_t(experts[index]) * bank->nb[2], offset, bank->nb[2]);
                f.host_bytes += bank->nb[2];
                slot.banks[b] = bank; slot.data[b] = bank->data;
            }
            slot.expert = experts[index];
            slot.layer = t.layer; ++f.fills;
            g.slot_index[(uint64_t(t.layer) << 32) | uint32_t(slot.expert)] = positions[index];
        }
        if (++f.clock == 0) { for (auto & group : f.groups) for (auto & slot : group.slots) slot.used = 0; f.clock = 1; }
        for (int position : positions) if (position >= 0) g.slots[position].used = f.clock;
        ggml_status status = GGML_STATUS_SUCCESS;
        if (gpu_count) {
            t.device_ids = *t.up->src[3];
            ggml_backend_sched_moe_ffn_bind(t.device_ids, f.device_ids);
            ggml_backend_tensor_set_async(gpu, &t.device_ids, pinned_gpu_ids, 0, ggml_nbytes(&t.device_ids));
            for (int b = 0; b < 3; ++b) {
                if (!t.banks[b]) continue;
                t.device_banks[b] = *t.banks[b];
                t.device_banks[b].ne[2] = int64_t(g.slots.size());
                t.device_banks[b].nb[2] = g.strides[b];
                t.device_banks[b].nb[3] = g.strides[b] * g.slots.size();
                ggml_backend_sched_moe_ffn_bind(t.device_banks[b], f.cache);
                t.device_banks[b].data = static_cast<uint8_t *>(t.device_banks[b].data) + g.offsets[b];
            }
            t.device_up = *t.up; t.device_down = *t.down;
            t.device_up.src[0] = &t.device_banks[0];
            t.device_up.src[1] = t.banks[1] ? &t.device_banks[1] : nullptr;
            t.device_up.src[3] = &t.device_ids;
            t.device_down.src[0] = &t.device_banks[2];
            t.device_down.src[1] = &t.device_up; t.device_down.src[2] = &t.device_ids;
            t.device_nodes[0] = &t.device_up; t.device_nodes[1] = &t.device_down;
            t.device_graph = {}; t.device_graph.nodes = t.device_nodes; t.device_graph.n_nodes = 2;
#ifdef GGML_USE_CUDA
            // Masked vector kernels can leave skipped rows untouched. Clear those
            // intermediates before DOWN quantizes them, without uploading zeros.
            ggml_backend_cuda_moe_copy_rows(gpu, &t.device_up, nullptr, &t.device_ids);
#endif
#ifdef GGML_USE_CUDA
            if (f.options & GGML_MOE_RESIDENT_CUDA_GRAPHS) {
                ++f.cuda_graph_calls;
                status = ggml_backend_cuda_moe_graph_compute(gpu, &t.device_graph, &t.graph_keys[size_t(tokens - 1)]);
            } else {
                status = ggml_backend_graph_compute_async(gpu, &t.device_graph);
            }
#else
            status = ggml_backend_graph_compute_async(gpu, &t.device_graph);
#endif
        }
        if (f.background_policy && adaptive)
            ggml_backend_sched_moe_ffn_promote(f, t, experts, missing, positions);
        // These nodes precede every consumer of DOWN and have no host inputs.
        // Queue the independent shared expert before joining the CPU worker.
        // Keep the recorded graph's allocation order: DOWN stays live throughout
        // this branch, so its storage cannot be recycled by these launches.
        if (status == GGML_STATUS_SUCCESS && overlap && overlap->n_nodes) {
            status = ggml_backend_graph_compute_async(gpu, overlap);
            f.overlap_nodes += overlap->n_nodes;
        }
        return status;
    };
    ggml_status status;
    ggml_status cpu_status = GGML_STATUS_SUCCESS;
    if (dispatch) {
        status = f.submit_gpu(launch_gpu);
        if (cpu_count || !gpu_count) cpu_status = f.compute_host(t);
        // Always join a launched job, including when CPU execution failed.
        if (status == GGML_STATUS_SUCCESS) status = f.finish_gpu();
    } else {
        status = launch_gpu();
        if (cpu_count || !gpu_count) cpu_status = f.finish();
    }
    if (cpu_count || !gpu_count) {
        if (status == GGML_STATUS_SUCCESS) status = cpu_status;
        if (status == GGML_STATUS_SUCCESS) {
            // One final upload and one masked overwrite preserve original row
            // order and the existing weighting/reduction. CUDA rows stay intact.
            if (gpu_count) {
                t.device_cpu = *t.down;
                ggml_backend_sched_moe_ffn_bind(t.device_cpu, f.device_cpu);
                ggml_backend_tensor_set_async(gpu, &t.device_cpu, t.host_down.data, 0, ggml_nbytes(&t.host_down));
#ifdef GGML_USE_CUDA
                ggml_backend_cuda_moe_copy_rows(gpu, t.down, &t.device_cpu, &t.device_ids);
#endif
            } else {
                ggml_backend_tensor_set_async(gpu, t.down, t.host_down.data, 0, ggml_nbytes(&t.host_down));
            }
            f.result_bytes += ggml_nbytes(&t.host_down);
        }
    }
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_synchronize(gpu); return status;
    }
    ggml_backend_event_record(f.completion); f.pending = true;
    if (probe) {
        f.wait_io();
        const double elapsed = double(std::max<int64_t>(1, ggml_time_us() - started));
        auto & sample = timing.misses[m][q];
        sample.us = sample.count ? sample.us * 0.75 + elapsed * 0.25 : elapsed;
        ++sample.count;
        if (sample.count == 3) fprintf(stderr,
                "ggml_backend_sched: moe-resident FFN latency type=%s tokens=%d misses=%d gpu_misses=%d concurrent_us=%.1f samples=%d\n",
                ggml_type_name(t.banks[0]->type), tokens, m, q, sample.us, sample.count);
    }
    ++f.layers; f.batch_layers += tokens > 1; f.layer_tokens += tokens;
    f.cpu_refs += cpu_count; f.gpu_refs += gpu_count;
    return GGML_STATUS_SUCCESS;
}
