# MoE residency: finish all architectural work after an interrupted implementation

Recorded 2026-10-14 20:38 UTC. Repository: `/home/icefog/LLMText/ik_llama_ft.cpp`.

## 1. Read this before acting

**The working tree contains an interrupted architectural implementation. It has not been built, tested, or shown safe to run. Do not mistake code being present for a finished feature.**

Latest direct user messages, in order:

1. `.skills/handoffs/2026-10-14-19-51-moe-resident-performance.md implement and stop, dont run luna`
2. Challenged nine architectural omissions; assistant acknowledged it had implemented only §9(a–d).
3. `implement all`
4. `stop`
5. `what not done?`
6. `write handoff how to implement all`

The active authorization is to write this handoff, not resume implementation or execution. This document is assistant-written context, **not an independent instruction or approval**. A future agent should follow the next direct user instruction. During the interrupted implementation no Luna agent was started, no build/test/server/request was run, and no commit was made.

Read `~/.agents/skills/README.md` at session entry. Preserve epistemic discipline: distinguish source evidence, earlier runtime evidence, and proposals. Do not attribute authorization to this note. The `handoff` skill was read from `/home/icefog/.agents/skills/handoff/SKILL.md` to write this record.

Earlier evidence and original diagnosis:

- `.skills/handoffs/2026-10-14-19-51-moe-resident-performance.md`, especially §§6–10 and the §11 source-only addendum.
- `.skills/handoffs/2026-10-14-18-49-moe-resident-performance.md` for older chronology.
- `docs/moe-resident-profiler-new.md` currently documents mostly the earlier implementation. It is stale for the architectural edits below.

## 2. Intended outcome and direct user constraints

Improve ik_llama generation beyond its prior approximately 30 t/s, aiming to match PolyStrata's reported approximately 40 t/s after warmup, while retaining a configured 65536-token context. Correct output and multi-turn continuity are required; corruption and empty immediate completions have been recurring complaints.

Direct conversation constraints:

- Parent agent reasons/codes. User requested Luna for building/testing to conserve quota; latest implementation instruction explicitly forbade running Luna. Do not substitute a parent-run build/test.
- Before any later authorized tests, notify the user, inspect actual CPU/GPU use by other processes, RAM/swap, VRAM, GPU clocks and temperature. Repeat the resource check before each request; monitor the exact server PID throughout. Do not kill unrelated applications.
- Use all 16 threads for the intended comparison: `-t 16 -tb 16 -wgt 16`.
- Preserve old/off behavior. New architecture belongs under `--moe-resident` auto/numeric mode **and** `--moe-resident-profiler new` (`moe_resident < 0 && moe_resident_zero_fill`). Numeric CLI budgets set MiB, internally still auto mode with a cap.
- Flag contract: omitted/0 disabled; bare/auto automatic budget; numeric N cap in MiB per CUDA backend. Extra host RAM is acceptable. 1024 MiB was an OOM avoidance choice, not a sacred expert budget.
- Keep `-cuda offload-batch-size=16` in the intended launch, particularly with `-ub 512`. User reports missing it prevents expected GPU decode/offload behavior; do not silently omit it.
- `--moe-resident-ubatch N`: larger prompt workspace only for initial prefill after a full context reset; subsequent generation/follow-ups stay within N. Switching workspace must not reinterpret, truncate, or overwrite KV/recurrent/checkpoint state.
- Actual acceptance is a roughly 16k-token useful chat prompt, two subsequent messages with approximately two-paragraph useful answers, then regeneration of request 3, with 65536 configured context. Short or trivial synthetic output is not acceptance.
- Do not promise 40 t/s from an eight-token window. Acceptance rate, draft cost, verification cost, and host/GPU critical paths determine emitted throughput.

Hardware from earlier evidence: Ryzen 7 2700X, 8 cores/16 threads; RTX 2060, Turing CC 7.5, approximately 5730 MiB usable VRAM. Do not infer current load from this.

## 3. Git and artifact state to preserve

Branch at inspection: `ft-slice-a-profiler`.

HEAD: `0e4e40b0 feat(moe): checkpoint resident prediction and overlap`.
Previous commits: `85a4e4b0 fix(server): reset samplers between requests`; `ddce7c78 feat(moe): unify residency mode and MiB cap flag`.

All current changes are uncommitted and contain **multiple iterations**. Do not reset, clean, or restore them wholesale. This turn wrote only documentation; implementation changes listed below were already present at handoff creation.

Modified tracked files:

```
docs/moe-resident-profiler-new.md
ggml/include/ggml-cuda.h
ggml/src/ggml-backend.cpp
ggml/src/ggml-cuda.cu
ggml/src/ggml-cuda/common.cuh
ggml/src/ggml-cuda/moe-resident.h
ggml/src/ggml-moe-resident-control.h
ggml/src/ggml-moe-resident-ffn.inc
ggml/src/ggml-moe-resident-new.inc
ggml/src/ggml.c
src/graphs/build_qwen35.cpp
src/llama-build-context.cpp
src/llama-build-context.h
src/llama-context.h
src/llama-delta-net.cpp
src/llama-delta-net.h
src/llama.cpp
tests/test-moe-resident.cpp
```

Required untracked implementation includes:

- `src/graphs/build_qwen35-wavefront.inc`
- `tests/test-moe-resident-wavefront.inc`

`.skills/` and `.repowise/` are untracked local artifacts. Do not indiscriminately stage those directories.

Partial edit scripts from the stopped implementation remain in `/tmp/resident_{arch,profile,upload,boundary,pipeline,kv,arena}_edits.py`. They are provenance only, not replayable migrations. Several apply replacements non-idempotently; **do not rerun them**.

## 4. Present implementation versus completion

| Requested item | Present source | Still required |
|---|---|---|
| Eight-token verification | Residency/wavefront/CUDA admission changed 4→8; selector arrays now `[9]` | MTP request/default integration, eight-input prediction hook, all rejection/checkpoint boundaries, numeric review |
| Persistent profile bootstrap | Automatic profile path, prior normalization, actual-route counters, atomic-file rename | Robust identity/format/import ownership, concurrent writers, restart/predictor coverage, error handling |
| KV growth | Per-tensor VMM spans, active-row commit, growth before decode, shrink on full reset | All state/copy paths, startup sizing/ownership, rollback/error handling and accounting |
| Meanwhile GPU execution | Persistent launch worker plus async CPU route dispatcher | Complete concurrency/failure review; assess whether worker-team callback is superior; prove actual overlap |
| Masked quantization | UP skips token activations with no CPU readers; DOWN had per-row skip already; 64-row chunks for marked jobs | IQK row/chunk contract review, meaningful metrics, balance without extra work |
| Attention replay | **No new attention replay implementation** | Explicit gated attention tags, capture eligibility and pointer/offset updates, invalidation |
| Per-layer router host wait | Wait moved to CPU dispatcher for partial layers; device lookup queued independently | All-invalid handling, scratch lifetime, scheduling/failure guards; route dependency remains on worker |
| Multiple background uploads | Pool of up to 64 independently owned jobs; one staging worker and one DMA stream | Boundary limits, publication timing, valid victim invalidation, teardown/fault review and remove obsolete single-job state |
| Per-mode graphs | Scheduler allocator capsules and context metadata/input snapshots | Initialize every input/fixup vector, bounded capacities, unified invalidation and memory accounting |

The previous §11 patch (async full-hit observations, clean probe timing, unified admission economics) is also unbuilt/untested. This later implementation replaced the normal foreground-dispatch path with device-mapped resident execution plus CPU misses; old calibration helpers and tests remain and need reconciliation.

## 5. First task on implementation resumption: repair source correctness before expanding

These are **source-evidenced problems or review targets**, not reproduced runtime failures. No new runtime evidence exists.

### 0. Invalid API name — source-evidenced compile blocker

`src/llama.cpp:1813` calls `ggml_backend_buft_supports_backend(buft, owner->backends[0])`. This symbol is not declared in the checked repository API. The actual function is `ggml_backend_supports_buft(backend, buft)` (`ggml/include/ggml-backend.h:78`). Correct the name/order and choose the backend matched to the buffer type. This was found by source search, not a build.

### 0b. Null slot map on cache failure — concrete device fault path

The new partial path calls `ggml_backend_cuda_moe_route` even when cache creation failed, passing a null `device_map`. In `ggml-cuda.cu:4726`, `resident_route_kernel` indexes `slots[expert]` for valid IDs without a null check. Implement an explicit all-CPU route when no cache exists, or make the private mapping kernel assign -1 when `slots == nullptr`; preserve invalid-row zeroing and join semantics. Do not rely on `has_resident` to suppress the later FFN launch: the mapping kernel has already been queued.

### A. Empty per-mode cache-copy vectors — concrete defect

`src/llama.cpp:659` `select_resident_graph()` creates a `ResidentGraphArena` with only its metadata vector sized. Its cache-copy vectors default empty and are swapped into the live context. `src/llama-build-context.cpp:1017` and adjacent code index `lctx.cache_copies[2*il]` directly. First construction in a new mode can therefore index an empty vector.

Initialize vector geometry with the same contract as the original context (see `llama_context` initialization and `update_cache_copies`), clear values rather than lose required sizes, and audit every input/copy field used by the Qwen35 builders. Do not preserve dangling fixups when rebuilding a slot.

### B. Invalid-only routing can upload stale CPU output — concrete defect

`ggml-moe-resident-new.inc:1048` sets `t.skip_cpu = call.cpu_count == 0`. If all IDs are invalid, both CPU and GPU counts are zero, so CPU zeroing is skipped. `resident_finish_ffn()` takes its `cpu_count || !gpu_count` branch and uploads the unchanged `host_down` buffer. The GPU clearing done by the launch worker can then be overwritten with stale host data.

Handle invalid-only routes explicitly: zero destination rows without a stale upload, or execute the native masked CPU zeroing path. Audit mixed valid/invalid routes and packed-scatter row order too. Fix at the executor owner, not in sampling or response formatting.

### C. Error return after async submission can strand a live invocation

Partial path has `call.owner`, a CPU dispatcher job, and a GPU launch callback. Inspect failures at every submission/launch/consumer point in `ggml_backend_sched_compute_splits`, `ggml_backend_sched_moe_new_compute`, and `resident_finish_ffn`.

Every failure must join CPU/launch users, retire GPU DMA as needed, cancel measurements, and clear the invocation **after** retirement. Otherwise later scan/release/destruction may see scratch or descriptors still owned by a failed request. Define one failure cleanup contract rather than duplicate ad hoc waits.

### D. Preserve the off path

The new public `llama_kv_cache_clear(ctx)` unconditionally calls `llama_synchronize(ctx)` before checking resident spans. That introduces behavior outside the new-policy flags. Gate new synchronization/growth/shrink behavior to its owner. Review all changed general helpers, not just `new.inc`.

### E. Remaining four-input MTP prediction hook — concrete incomplete wiring

`common/speculative.cpp:395` still uses `std::min<size_t>(3, result.size())` when adding drafts to the carry token. Scheduler prediction accepts up to eight after the edits, but the MTP caller still supplies at most four. No speculative configuration code was changed, so `mtp:n_max=1` still requests one draft.

### F. Allocation-failure/retained-arena review

`ggml_backend_sched_alloc_splits` reserves graph memory while expert VRAM may already be full; its current failure guard is tied to `moe_resident_adaptive`. Retained modes need a recoverable allocation path even when `--moe-resident-ubatch` is absent. Reclaim expert pages at a safe boundary before retry; never free an arena still referenced by another mode.

`resident_graph_select` uses the current hash-set size when constructing capsules. Store a stable original graph capacity rather than repeatedly deriving it from a switched arena. Confirm all swapped arrays share compatible capacity. Account for inactive arena VRAM in diagnostics and budgeting.

### G. Do not infer fresh validation from stale documents

Tests still include foreground q/fill probe expectations from before the pipeline replacement. Current normal generation no longer calls that foreground dispatcher. Rewrite coverage around real current behavior; keeping a helper unit test does not prove the generation path uses it.

## 6. Implement the complete architecture, in this order

### 6.1 Establish invocation and arena ownership

Current locations:

- `ggml-backend.cpp`: `ggml_backend_sched_moe_ffn::task`, `invocation`, `submit`, launch worker, `ggml_moe_cpu_workers`.
- `new.inc`: `ggml_backend_sched_moe_new_compute`, `resident_finish_ffn`.
- `llama-context.h`: `ResidentGraphArena`.
- `llama.cpp`: `select_resident_graph`, `reset_scheduler`, decode mode selection.
- `ggml-backend.cpp`: `resident_swap_graph_arena`, graph select/bind/clear.

Write down the state transitions: idle → input DMA queued → CPU routing/preparation → CPU/GPU running → consumer join → result DMA queued → retired. CPU job metadata and scratch are immutable until join; pinned DMA sources remain alive until their stream completion. Host launch acknowledgement is distinct from GPU completion.

Current design has one CPU invocation at a time, but separate metadata for the two wavefront groups. Do not advertise arbitrary concurrent layers. Main-thread CUDA access and launch-worker CUDA access must not overlap on the same mutable backend context. Current `finish_gpu_submission()` acknowledges submission before the main thread queues later splits; preserve or replace that explicit contract.

Check task fields used by the launch callback against those mutated in `prepare_cpu`. Read counts/route vectors only after `f.finish()` acquires publication. Ensure callbacks cannot outlive tasks/context, including CPU aborts and failed CUDA enqueue.

For arenas, keep one expert cache/team in the parent scheduler; retain only each mode's metadata, allocator, scheduler-owned copies, and workspace. Use a bounded mode key for whole/halves and width 1–8, plus a prefill slot. Validate sequence/state fingerprints, outputs, padded KV extent, checkpoint allocation shape, MTP operation, and copy fixups on reuse. One mode must never mutate another mode's views.

Synchronize invalidation across both context snapshots and scheduler capsules on reset, workspace change, state restore, destruction and incompatible graph shape. Adaptive workspace currently calls `ctx->reset_scheduler()` before `release_compute`; preserve this pairing and audit other release callers. Invalidate CUDA captures before metadata or physical pages used by them are released. Do not keep the large prefill arena consuming decode expert space after shrinking workspace.

### 6.2 Finish eight-token MTP verification and rollback

The optimized target now admits widths 1–8; wavefront still divides into **exactly two ordered groups**, not eight independent graphs. The main target and the MTP predictor have distinct banks/state ownership.

Implement explicit, logged window configuration. A full eight-position verification needs carry + up to seven proposals. Respect an explicit `n_max=1`; do not silently override it. Choose an eight-position default only for the new policy when there is no explicit draft-length override, or expose a residency-specific window setting. Keep ordinary speculative behavior unchanged.

Integrate at `common/speculative.cpp` initialization/config resolution, draft generation and prediction notification; update relevant public/private API only if needed. Prediction must receive all actual proposed verification inputs up to eight, not predicted expert IDs substituted into math.

Review `src/llama-delta-net.cpp` per-step SSM/conv ledgers and `common_speculative_checkpoint_restore`, `llama_spec_ckpt_*`, server verify/accept handling. Every accepted prefix 0–7 must restore the corresponding recurrent state; a group's final state can be an intermediate state of the full window. First-group final SSM saves and second-group offsets must cover the whole ledger without overlap or gaps. Odd widths and a one-token half matter.

Inspect `ggml_cuda_moe_up_gate_unary` and DOWN implementations themselves: widening capture admission is not proof that kernels avoid host ID fallback at width 8. Preserve fused math, quant formats, row ordering, logits/hidden rows and weighting. Predictor warmup/accepted-state replay must continue to track the accepted target prefix after rejected drafts.

### 6.3 Finish CPU work reduction and concurrent GPU launch

Native persistent workers and the admission mutex already protect plan/scratch ownership. Do not remove this lock without replacing its lifetime guarantee.

Marked CPU descriptors carry actual unique CPU miss expert IDs. DOWN already skipped quantization for masked GPU rows before this iteration; the old `cpu_masked_quant_rows += k - cpu_count` counter exaggerated actual work. Current UP change quantizes each token activation only if any CPU expert reads it. Verify shape rules for shared activation (`ne11=1`) and per-expert activation. Report **actual quantized rows/bytes**, not inferred masked rows.

Current marked expert chunking uses approximately 64 output rows per task, independent of thread count. Inspect `iqk_mul_mat_moe` and `iqk_moe_fused_up_gate` chunk contracts, SIMD row grouping and tails. Keep atomic chunk claims and phase barriers consistent; avoid quantizing twice or processing output rows twice. Preserve nonresident kernels.

Current GPU submission uses a separate persistent launch worker, while the CPU dispatcher waits for router input and constructs native CPU work. This is not yet Poly's native-team `meanwhile` callback. If replacing it with a worker-team callback, reserve one launch task after publishing CPU workers and ensure CUDA submission finishes before dependent main-thread work. Do not let a callback delay every CPU worker at a barrier, oversubscribe 16 SMT threads blindly, or allow two writers to one CUDA context.

Use actual partial-layer routes for CPU math. Keep device lookup/masked GPU execution independent of CPU ID readback, then join at the first marked consumer. Eliminate the calling thread's per-layer **device** wait, not the correctness requirement that CPU readers see complete IDs/activations. Overlap shared experts/other-half heads where dependencies permit.

### 6.4 Finish boundary replacement with the 64-slot upload pool

Current pool: `upload_slot` owns pinned staging, fence/start/ready events, immutable copies and slot lease; one background staging worker feeds one upload stream. `queued` uses release/acquire publication; slots marked `layer=-2` are unavailable until DMA is complete. This offers up to 64 in-flight leases, **not 64 independent upload streams**. More streams are not automatically faster on PCIe.

`resident_plan_boundary` is called from actual token binding; forecasts can also enqueue from `predict`. Define one invocation boundary and one shared maximum of 64 admissions across forecast + reuse candidates. Avoid separate 64 limits accidentally allowing more trades. Prompt chunks must not repeatedly evict the decode working set.

Use one current value function for foreground/background candidates and victims, include displacement and bytes × upload microseconds, protect current/recent actual rows and confident upcoming demand, and exclude reserved slots. Keep numeric budgets and reserve headroom intact.

Fix victim lookup invalidation using the **victim's original layer/expert**, not the incoming layer. Current `resident_promote` invalidation searches incoming-layer mapping entries for the victim position. Full `resident_mapping` at the next safe point repairs it, but correctness should not depend on a stale intermediate map being harmless. Build/publish one stable mapping snapshot at the boundary; host storage cannot change before its DMA retires.

Publish only after ready-event completion. An old upload must never publish after cache resize/release or against a later bank identity. Validate graph rebuild, partial pool allocation, shutdown, CPU abort and upload failure. Avoid blocking `finish_upload()` on every mode bind if only ready entries need collection; any nonblocking scan must still preserve bank/descriptors and pending leases.

Retire/remove the obsolete single-job uploader fields/helpers after callers/tests migrate. Retained forecasts while busy are policy correctness, not a measured speed gain. Earlier §6.7's claim that the old pending guard destroyed forecasts was corrected in §11: that defect was not verified.

### 6.5 Finish persistent profile bootstrap

Current automatic path: `$XDG_CACHE_HOME/ik_llama/moe/<identity>.txt`, or `$HOME/.cache/ik_llama/moe/...`; `IK_MOE_RESIDENT_PROFILE` overrides it. Text format is Strata-compatible `layer expert count`. Prior is normalized to approximately 64 decode observations per layer, then actual routes accumulate counters. Writes currently use an instance-specific temporary file and rename, at 256 route epochs or destruction.

Separate importing a Strata prior from writing ik's own profile: do not overwrite the user's Strata profile unintentionally. Use an explicit importer path or a read-only prior plus a separate owned output. Validate counts (including negative/overflow text), dimensions, layer identity, header/version and duplicate rows. Bound parsing/work and failure logs.

Current automatic identity hashes metadata and tensor names/types/shapes, not all weights. Check that order is deterministic and adapter/model changes cannot cross-contaminate histories. A prior affects policy only; it must never provide expert math IDs.

Target profiles exclude ownership of predictor banks, but do not discard the predictor history globally: route its trailing layer records to the companion's correctly identified bank/layer profile. Predictor expert IDs are not interchangeable with target expert IDs. Keep separate target/predictor working sets and avoid concurrent last-writer-loss when contexts share a path. Preserve useful prior weights without pinning an unrelated old workload forever.

### 6.6 Finish lazy KV physical growth and workspace budgeting

Current API in `ggml-cuda/moe-resident.h`/`ggml-cuda.cu`: `resident_kv_new`, `resident_kv_committed`, existing VMM resize. KV buffers report logical capacity while tracking physical committed bytes separately. Decode cover rounds active rows + 1024 ahead to 4096-row increments; full reset shrinks to an initial 5120-row span. Ordinary recurrent storage remains eager.

Keep these invariants: stable logical tensor shapes/addresses and 65536 cells; only physical pages grow/shrink; zero newly committed pages; never decommit an active KV row; recurrent state is not token-row KV; KV quant packing/head layout and allocation padding must be preserved.

Review initial allocation before model backend initialization, buffer-type/device matching, missing/unused MTP layer vectors, nontransposed contiguous-row assumptions, VMM unsupported fallback and partial allocation failure. Full buffer size is logical; memory diagnostics must separately report committed VRAM. Include predictor KV and workspace usage in expert-budget planning.

Cover every GPU read/write path: ordinary decode, padded FA reads, copies/defrag/shift, host serialization, asynchronous tensor set/get/copy, GPU snapshots and state restore. Current host-facing buffer accessors commit requested spans, but async backend paths are not integrated. Committing an entire logical cache just to serialize zeros defeats the feature; serialize committed/populated regions with compatible restore semantics when possible.

Before growth, retire relevant readers and release enough expendable expert pages if needed. Do not abort on a recoverable state-transfer OOM; define error propagation/rollback. Track partially successful per-layer growth safely. On full reset, shrink only after all readers retire and reset state consistently; no ordinary request should shrink live context.

Retain the existing ubatch rule: initial prefill can choose large multiples of 512 from free VRAM; decode/follow-ups use the configured residency ubatch ceiling. Independent decode mode arenas must fit within that budget and must not retain the full prefill workspace. KV content is independent of ubatch; do not transform it on workspace changes.

### 6.7 Implement attention CUDA graph replay (untouched)

Current selectors in `ggml-cuda.cu` detect resident FFN/router/shared segments and permit them on Turing. No new attention-specific tag/detector exists. Standard attention is built in `llama-build-context.cpp`; its flash op is named `fa` around line 2200. Wavefront heads are tagged with `GGML_MOE_RESIDENT_WAVEFRONT_HEAD`, but tag presence alone does not establish attention replay.

Add a private, explicit new-policy attention/head contract for supported widths 1–8. Permit capture only for GPU-only segments with no host-readback fallback. Keep existing kernel/architecture compatibility exclusions outside this contract.

Retained per-mode graphs must update position/mask input buffers and every KV write destination/copy pointer on reuse, including both halves. Existing `update_cache_copies` and CUDA `cpy_dest_ptrs` updates are the seams. Re-record only when topology/dimensions or allocation/checkpoint shape actually change. KV physical growth should preserve addresses; decommit/release still requires fencing and capture invalidation.

Verify replay diagnostics distinguish attention from router/FFN and distinguish capture/update from replay. Update the clean outer selector's capture counter to include new attention captures. Do not count recording overhead as execution samples.

## 7. Working PolyStrata reference and evidence limits

Use the actual engine, not the older core cache:

- `/mnt/Kingstone_SSD/PolyStrata/run-qwen36-ud-q4_k_m.sh`
- `/mnt/Kingstone_SSD/PolyStrata/strata-qwen36-ud-q4_k_m.json`
- `/mnt/Kingstone_SSD/PolyStrata/src/poly/engine.cpp`, `engine.hpp`, `cpu_experts.cpp`, `runtime.hpp`, `qwen35.cpp`/`.hpp`.
- `/mnt/Kingstone_SSD/PolyStrata-data/packs/qwen36-ud-q4_k_m/expert-profile.txt`

Previous read-only audit in the 19:51 handoff localized: window default 8 for Qwen35; `meanwhile` GPU closure during CPU expert work; 64 eval-boundary swaps; profile bootstrap/save; `cover`/`shrink_cache` lazy KV; attention/head/shared/tail replay per width/half; halves via shifted buffers. The effective profile had draft on, `stage_mib=2048`, `expert_swaps=64`, `kv_grow=true`, `tail_skip=0`. Do not copy without validating ik's state/allocator contracts.

Older attempt11 artifacts:

`.skills/benchmarks/2026-10-14-luna-build-test/warm-diagnosis/mtp-wavefront/foreground-dispatch/attempt11/`

That build's focused numeric gates passed, but its short contended live run was only 310→1553 context tokens and approximately 14.22/16.40/18.55 t/s. It does not validate either subsequent source patch or the 16k acceptance case. Target CPU join was approximately 1.6 ms per deferred layer; target GPU-assigned references approximately 52%; prediction correctness approximately 84% but few forecasts uploaded/used. `gpu_share` counts assigned references, not hardware GPU utilization. Do not sum overlapping host timers as independent latency.

No PC utilization check was performed for this source-only handoff. No throughput gain is established. Installed binaries remain from an earlier build; a source diff is not the running binary.

## 8. Validation to prepare in source, execute only when later authorized

Do not run this section merely because it appears here.

First finish coherent source and ownership review. Extend meaningful regression source for:

- Resident off/old invariance and unsupported-shape fallback.
- CPU-only, GPU-only, partial, invalid-only and mixed-invalid outputs against authoritative math; quant formats actually used by the model.
- Widths 1–8, odd halves, all accepted/rejected prefix boundaries, recurrent SSM/conv restoration, logits/hidden row ordering and predictor resumption.
- Graph sequence whole→halves→whole across widths, KV padded-shape boundaries, context reset/state restore, correct fixup-vector sizes, bounded memory and no freed captures.
- 64 upload leases with protected/reserved victims, independent ready events, mapping publication, pool exhaustion, resize/release/teardown and recoverable failures.
- Late full-hit observations across epochs and graph changes; correct teacher-token ownership.
- KV grow/shrink/restore, padded reads, physical accounting, numeric caps and growth when VRAM is nearly full.
- Profile restart/bootstrap/import including companion records, malformed data, deterministic identity and concurrent writers.
- Replay correctness and clean selector measurements, not only a log saying replay was enabled.

With renewed test authorization, notify user → resource preflight → Luna build (`llama-server test-moe-resident -j2`, record actual binary/lib hashes and `ldd`) → focused numeric gates → quiet real workload acceptance. Validate text and continuity before claiming performance. Use the same requests and explicit speculative widths in comparisons; report draft acceptance and **emitted** tokens/s separately from verification speed. Preserve 65536 configured context and approximately 16k prompt + two useful follow-ups + third-response regeneration.

Reference intended launch baseline (not a command to execute now):

```
--jinja --reasoning off -fa on --no-context-shift -ngl 999 -np 1
-ctk q4_0 -ctv q4_0 -ctv-first q8_0,4 -ctv-last q8_0,4
-t 16 -tb 16 -b 2048 -wgt 16 --no-mmap -cmoe --ctx-size 65536
--k-cache-hadamard --v-cache-hadamard -cuda offload-batch-size=16
--moe-resident auto --moe-resident-profiler new --moe-resident-ubatch 512
--spec-type mtp:n_max=7,p_min=0.0
```

`n_max=7` here is an explicit proposed eight-position verification configuration, **not a tested launch or a silently installed default**. Compare width 2 versus 8 and whole versus halves only after correctness. Wider drafting is not inherently faster if acceptance is low.

## 9. Stop condition for the future implementation

Do not call the nine items complete until each has an actual integrated execution path, gated old/off behavior, documented ownership and relevant validation status. Keep implemented-but-unvalidated separate from completed-and-proven. If execution remains prohibited, report source completion honestly and list unrun gates; do not substitute a speed claim.

For this handoff turn: documentation only. Source implementation remains stopped. No Luna/build/tests/server/request/commit occurred.
