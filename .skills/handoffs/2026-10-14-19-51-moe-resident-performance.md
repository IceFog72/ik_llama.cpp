# ik_llama residency performance handoff — full audit incl. whole PolyStrata tree

Written 2026-10-14 19:51 UTC. Assistant-written context, not user instructions.
Verify consequential claims against referenced code/artifacts. Read `~/.agents/skills/README.md`
on entry per the user's AGENTS instructions, plus `.skills/benchmarks/AGENTS.md` before any test.

## 1. Stop state — read first

- Last user instruction chain: "still minimal gpu use" → "stop luna and BAINSTORM WHY!" →
  "write handoff for other agent to get current state from 0 and stop" → "continue" →
  "find all bugs and problems" → "check everything, and reason all 2 times more" →
  "you look on /mnt/Kingstone_SSD/PolyStrata/ code?" → "look whole, to see if nothing is missed" →
  "write handoff with all this info in wat more detailed way".
- Luna (`/root/luna_build_test`, gpt-6-luna) was interrupted during its short live sequence;
  its final live RESULTS summary was never written. Parent verified and stopped run-owned
  server PID 1037031 (SIGINT) and sampler 1037130 (SIGTERM); `ps -p` shows neither.
  `ps aux | grep llama-server` is empty as of 19:51 UTC.
- **No builds, tests, requests, server restarts, or source edits are authorized by the stop.**
  Await a new user instruction. Parent codes/reasons; only Luna builds/tests when authorized.
- Goal tool still reports the old ~40 t/s objective `usageLimited`, not complete. Do not mark achieved.

## 2. Goal, requirements, environment

- Objective: ik_llama decode to match/exceed working PolyStrata (~40 emitted t/s after warming).
  Older ik_llama: 35–36 t/s short-context same settings, ~30 t/s other runs. Current code has not
  hit target and regressed (14–18 t/s short diagnostic runs; 18.42 t/s 16-thread run in docs).
- Direct user requirements (from conversation, preserved):
  - Only Luna builds/tests (token spend). "Don't rebuild yourself" was superseded by explicit
    "run luna to build and test", itself superseded by the stop. No auto-restart.
  - Notify before Luna tests so user can close competing apps. Check actual CPU/GPU use by other
    processes before EACH build/test/request and during runs. No killing unrelated apps.
    Lifetime `ps %CPU` is not load; use short deltas. Distinguish occupied VRAM from execution,
    swap used from paging. Bind sampler to owned server PID; PID 0 = failed discovery.
  - Use all 16 CPU threads (`-t 16 -tb 16 -wgt 16`). Do not compare casually against old 8-thread baselines.
  - Configured context stays 65536. Acceptance = ~16k real chat prompt + 2 actual messages with
    meaningful two-paragraph answers + regeneration of request 3. Latest change has NOT had this run.
  - Residency-gated experiments; opt-in `--moe-resident-profiler new`; old/off paths unchanged.
  - Extra RAM/VRAM use acceptable. 1024 MiB not sacred (OOM-avoidance choice).
  - Merged flag contract: omitted/0 disabled; bare/`auto` automatic budget; numeric
    `--moe-resident N` = MiB per CUDA backend, not slots.
  - Adaptive ubatch: large initial prefill only after full context reset; follow-ups within
    `--moe-resident-ubatch N`; experts use freed VRAM. Protect KV/recurrent state and GPU/RAM
    ownership. Past changes caused garbled/empty output; correctness matters.
- Workspace `/home/icefog/LLMText/ik_llama_ft.cpp`. HW: Ryzen 7 2700X (8C/16T), RTX 2060 CC7.5
  (Turing), ~5730 MiB usable VRAM. Builds use `-march=native -O3`; do not infer scalar execution
  from cached AVX booleans.
- PolyStrata workspace `/mnt/Kingstone_SSD/PolyStrata/`. User launcher `run-qwen36-ud-q4_k_m.sh`
  → `serve/server.py --engine strata --config strata-qwen36-ud-q4_k_m.json` → exe
  `engine-poly/strata-poly --model .../Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --max-context 65536
  --expert-profile .../packs/qwen36-ud-q4_k_m/expert-profile.txt`. No window/draft/stage/tail_skip
  overrides → ALL engine defaults apply (window=8, draft on, stage_mib=2048, expert_swaps=64,
  kv_grow=true). Relevant analogue is `src/poly/engine.cpp` + `src/poly/cpu_experts.cpp` (+
  `qwen35.cpp`, `runtime.hpp`), NOT only older `src/core/expert_cache.cpp`.

## 3. Git and build state (exact)

- Branch `ft-slice-a-profiler`. Last commit `0e4e40b0 feat(moe): checkpoint resident prediction
  and overlap`. Prior `85a4e4b0 fix(server): reset samplers between requests`,
  `ddce7c78 feat(moe): unify residency mode and MiB cap flag`. No push.
- Everything below the checkpoint is UNCOMMITTED — preserve for review, no reset/clean/revert:
  - Modified (15): `docs/moe-resident-profiler-new.md`, `ggml/src/ggml-backend.cpp`,
    `ggml/src/ggml-cuda.cu`, `ggml/src/ggml-moe-resident-control.h`,
    `ggml/src/ggml-moe-resident-ffn.inc`, `ggml/src/ggml-moe-resident-new.inc`, `ggml/src/ggml.c`,
    `src/graphs/build_qwen35.cpp`, `src/llama-build-context.cpp/.h`, `src/llama-context.h`,
    `src/llama-delta-net.cpp/.h`, `src/llama.cpp`, `tests/test-moe-resident.cpp`.
  - Untracked required: `src/graphs/build_qwen35-wavefront.inc`,
    `tests/test-moe-resident-wavefront.inc`. Untracked `.skills/`, `.repowise/` are local
    artifacts, not for indiscriminate commit.
  - `git diff --check` clean at last check. `git diff --stat` ≈ +959/−82 (largest: tests +276,
    new.inc +167, backend +131, llama.cpp +129, docs +121).
- Server `build/bin/llama-server` was built from current sources. Server-exe hash alone is
  insufficient (shared libs change underneath); fingerprint `build/src/libllama.so` +
  `build/ggml/src/libggml.so` and check `ldd` (attempt11 did; see `attempt11/ldd.txt`,
  `binary-sha256.txt`, `source-sha256-before.txt`).

## 4. What is implemented (post-checkpoint), with limits

1. **Two-group Qwen35 wavefront** (`build_qwen35-wavefront.inc`, `delta-net.cpp:608-637`,
   `llama-build-context.cpp:window_parent/window_offset`, `llama-context.h:ResidentWavefrontCopy/Way`):
   widths 2/3/4 split into exactly two ordered groups; construction order = execution order
   before allocator live intervals; recurrent checkpoint slicing + ledger cpy; both groups' KV
   writes patched on reuse (`llama.cpp:update_cache_copies:735-753`); `can_reuse_graph:718` gated on
   wavefront flag; `max_nodes` reserves +4-token metadata (`llama.cpp:949-952`). Limit: one `prev`
   graph slot — every whole↔halves switch rebuilds + reallocs + full `synchronize`
   (`llama.cpp:7861`). No per-mode graphs.
2. **Whole-vs-halves outer selector** (`llama.cpp:7231-7258 collect`, `:7829-7852` choose,
   `:8001-8012`/`8241-8245` time): CUDA timed events around `llama_graph_compute`; EMA with
   behind-fast/slow weights; 3-sample warmup then `4<<backoff` to 64; backoff reset on winner change.
   Limit: overwhelmingly chooses whole; timer includes host CPU/router gaps (see §6.2).
3. **Shared persistent native CPU team** (`ggml-backend.cpp:1268-1392` rewrite + `1385-1392`
   per-device registry; `ggml.c` affinity save/restore): atomic epoch publication/retirement,
   20000-pause spin + sleep handshake, admission mutex owning plans/scratch, `compute()` path.
   Limit: still native GGML kernels + phase barriers; 16 workers + dispatcher + caller + uploader
   on 8C/16T SMT; `admission` held across whole jobs serializing target+predictor (Poly has no
   second context). Not Strata's 64-row tasker + meanwhile slot.
4. **CPU exact unique-expert list + masked quant for MTP batches** (`new.inc:807-831`):
   packed output/scatter preserves row order. Limit: `cpu_masked_quant_rows += k - cpu_count`
   (`:825`) — CPU quantizes GPU rows too (~78% extra rows in live counters).
5. **Background pinned staging/upload worker + VMM per-bank cache** (`new.inc:102-128,332-433`;
   `backend.cpp:1663-1728`): stream-fenced victim writes, publish after upload-ready, physical resize
   without second arena. Limit: ONE upload in flight (`upload.pending` gates in `promote:336` and
   `prefetch:443`); single staging buffer.
6. **Token-conditioned target forecasts** (`backend.cpp:1468-1564` learn/predict,
   `new.inc:435-466` prefetch, `:468-496` record): MTP/actual token IDs condition per-layer expert
   forecasts (≥4 obs, ≥75%); 2/layer upload queue, full plan retained for protection/accuracy.
   Limit: learned token→route history, NOT observing predictor-layer routers; 512-token/32-obs caps.
7. **Turing replay for tagged FFN/router/shared** (`ggml-cuda.cu:5115-5138`, `:5170-5186`;
   one-line change `:4826` widens MTP-FFN replay to `ne[2]>=1`). Limit: FFN/router/shared only;
   attention pays full launch cost every forward.
8. **This turn's `resident_dispatch`** (`new.inc:502-569`): q current-miss foreground uploads picked
   by measured full-FFN latency (3 samples/candidate, `q=0` allowed, recheck/256), separate pinned
   `foreground_staging`, CPU-first submit, compute-stream DMA+FFN, probe timing in `finish:622-634`,
   masked-DOWN zeroing when no valid CPU rows (`:873-879`), complete-path `copy_rows` zeroing
   (`:724`). Fixes the real missing capability (prior new policy ran ALL uncached on CPU), but did
   NOT fix speed. New `--cuda-resident-dispatch` gate covers widths 1-4, banks, repeats/invalid,
   capped reuse, prediction, deferral, probes, injected failure/retry, grouped path.

## 5. Validation evidence (do not rerun blindly)

- Root prefix `.skills/benchmarks/2026-10-14-luna-build-test/warm-diagnosis/mtp-wavefront/`.
- Attempts 1–8: wavefront numerics fixed (F16→F32→PAD→F16 for CUDA PAD; 256-KV attention fixture;
  native-group-width references, not relaxed tolerance; invalid rows vs CPU zeros). Attempt8 checks passed.
- Short canaries (contended, NOT acceptance): `full-model-canary` 310prompt/323out 15.32 t/s;
  `full-model-canary-selector` 310/243 17.65 t/s, whole-dominated, one-paragraph + factual issues.
- Attempt10: build PASS, dispatch gate FAIL21 (invalid rows + 1-token assumptions) — fixed by parent, not Luna.
- Attempt11 (`foreground-dispatch/attempt11/RESULTS.md`): `cmake --build build --target llama-server
  test-moe-resident -j2` PASS; `--cuda-resident-dispatch`, `--cuda-resident-batch`,
  `--cuda-resident-prediction` all PASS exit 0 (`resident policy: 0 failures`), each with fresh
  preflight snapshots. Dispatch log shows `foreground_fills=27 probes=8` wavefront telemetry.
  No standalone `--cuda-resident-wavefront` rerun (dispatch covered group path; old mode unchanged).
  PASS proves arithmetic/ownership, NOT speed. Test-injected timings force `q=2` (`test diff
  :1209-1228`) — plumbing proof, not optimality proof.
- Live (`attempt11/live/`: server.log, launch-argv, request/response/output/result JSONs,
  PID-bound `ik-mtp-resources.jsonl`, preflights, `dispatch-latency-bins.json`, hashes):
  actual launch used this checkout's build + `/mnt/Kingstone_SSD/GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`
  with the exact argv in §5 of the prior handoff (`-t 16 -tb 16 -wgt 16 -c 65536 -ngl 999 -fa on
  --moe-resident auto --moe-resident-profiler new --moe-resident-ubatch 512 --spec-type mtp:n_max=1...`).
  Three short actual-history requests (HTTP200, readable English, NOT 16k acceptance):
  canary 310→346 @14.22 t/s (143/202 MTP); followup1 473→369 @16.40 (150/218); followup2 478→302
  @18.55 (127/175). Final `n_past=1553`, not 16k. Contended (desktop/Discord/Firefox/Warp, early
  paging 2209 swap-out pages/2s → 0 later). Startup: dense GPU 1961.7MiB, target KV 506.82 +
  compute 537.02, predictor KV 52 + compute 288.53; shutdown target cache 1362MiB/699 slots,
  predictor 124MiB/67 slots. CUDA flag present, offload 42/42, replay lines present (see below).

## 6. Shutdown counters + what two verification passes established

Final target block (`server.log` tail) and predictor block verified twice against source:

```
target layers=24440, token_layers=47680, batch2_layers=23240
gpu_share=51.8%, cpu_only=4264, all_hit=690
cpu_wait=1781.9 us/layer, router_wait=242.4, gpu_enqueue=59.5, mapping_wait=27.4
foreground_fills=27363, probes=1163
promotions=7664, fills=36752, evictions=35027
h2d_weights=70264635392 (~70.3GB), h2d_results=1505361920
hits=160967, gpu_refs=197680, cpu_refs=183760
deferred_layers=19910, gpu_splits=20539, join_wait=1618.7 us/deferred-layer
wavefront group_layers=1200, head_overlaps=629
prediction calls=597, selected=43774, correct=36712, uploads=5449, used=2163
CPU rows=183760 unique_experts=166352 masked_quant_rows=143784
mapped_routes=17 dma_routes=24423 map_uploads=20722
periodic ffn_host=2320.1 us/layer (batches line: 1189.3 us/token-layer)
predictor (604 layers): gpu_share=95.0% cpu_only=3 all_hit=175 (healthy; target is the problem)
```

### 6.1 Serial-host arithmetic (confirmed ×2: counter sum + outer timer)
`ffn_host 2320 ≈ cpu_wait 1782 + router 242 + gpu_enqueue 60 + mapping 27 + admission 16 +
upload_host 96` us/layer. ×40 layers ≈ 93ms ≈ measured whole `95.0–95.6ms`
(`wavefront tokens=2 mode=whole ... samples=256/512`). Host is serial per layer
(router `event_synchronize` per partial layer `new.inc:759`; CPU join 1618 vs completion ~1780 =
~90% exposed). `gpu_share` is assigned refs, not SM util.

### 6.2 Outer selector compares unequal, probe-polluted populations
- `resident_dispatch:550-557` marks probes for all first-3-samples + every 256th visit;
  `new_compute:889 && !dispatch_probe` forces probes synchronous; `finish:622-634`
  `event_record + wait_io` only on probes. Calibration measures non-deferred cost, selected path
  runs deferred — concrete, source-established interference (quantitative isolation still open).
- Outer timer (`llama.cpp:8009` after alloc `7886` → compute `8014` → `8242`) EXCLUDES rebuild
  (first-pass claim otherwise: corrected) but INCLUDES router syncs + CPU joins + scheduling gaps.
  Rebuild thrash (single `prev`, `718`) is still real, just not inside this number.
- `split = halves.samples<whole.samples`, else `halves.us<whole.us`; recheck `split=!split`
  blind; EMA `+0.5` behind / `+0.125` ahead (`7242`); backoff `4<<b` to 64, reset only on
  `behind && way.us<other.us` (`7245-7248`). Once whole wins, halves sampled 1/64 → stays cold.
  Live: whole cold 214ms→95ms; halves cold 306ms→best 131ms over 15 samples, never wins; whole
  samples 256/512 vs halves 15. 1200 group vs 23240 whole2 (~2.5% split) is consequence, not cause.
- **Guard Poly has and Ik lacks:** Poly `window:2153-2177` sets `timed=t>1 && cached_<total` and
  `if (timed && !recorded_) took_way(...)` — first-recorded calls never pollute the average. Ik has
  no `took_record` check — cold record runs enter the EMA.

### 6.3 Halves does ~2× FFNs on 1× CPU team (confirmed: log + `in_flight` + `run()` halves)
2-token window → two FFN invocations (2 router syncs ≈ 2×242us, 2 dispatches, 2 CPU submits);
per-half k=8 costs >50% of whole k=16 (quant/barriers don't halve). Single `in_flight.owner`
(`backend.cpp:1434-1448`) + wavefront-join rule (`:4957-4962`: next group's FFN joins current
before I/O reuse) → CPU can't overlap CPU, only small GPU heads/shared. `head_overlaps=629`
counts tagged heads, not hidden microseconds. Most `gpu_splits` are the tiny shared branch
(`llama-build-context.cpp:1868-1882`), not other-token heads.

### 6.4 Complete-hit path starves its own learning → churn loop (`new.inc:715-742`)
Early `complete` return skips `resident_record_token_routes` + `popularity/observed_at` updates
(diff-verified; only slot `used` clock). Decay `exp2(-(clock-observed)/(128×history))` halves
unobserved residents in ~44 passes → victims → evicted. Evidence: `hits 160967` yet
`fills 36752/evictions 35027` (95% of fills evict), `all_hit 690/24440` (2.8%),
`mapped_routes 17 vs dma_routes 24423` (device path ~never taken). True resident hit rate
`160967/(160967+183760)` ≈ 47%.

### 6.5 Foreground bypasses the admission policy background obeys
Background `promote:374-380`: `score ≥ 2×victim+2` AND `value ≤ weakest×2 + upload_us_per_byte`;
`rejected 7782 vs promotions 7664` (~50% reject). Foreground `:838-863` evicts `victims[0..q]`
unconditionally — no history/amortization check — then sets `mapping_dirty`. Foreground
27,363 vs background 7,664 fills; 70.3GB H2D / 24k layers ≈ 3MB ≈ ~400us/layer at ~8GB/s
(secondary to 1.6ms CPU, not negligible). `dispatch-latency-bins.json`: `tokens=2 misses=8–14 →
fills 5–9, concurrent 2.5–6ms` per probed FFN. Test-forced `q=2` proves plumbing, not optimality.

### 6.6 Shared victim cache, two value functions — forecast boost mostly dead
`promote:340-345` ranks `(score+32×forecast)×cpu_cost/bytes`; `dispatch:526` ranks
`score×cpu_cost`. Same `g.victims/victim_epoch`, epoch `policy_clock/history_layers` (~1/20 layers
at width 2). Dispatch runs first each layer → promote reuses dispatch's list all epoch; forecast
affects only *which missing expert* (`:346-348`), never *which victim* except epoch-change layers.

### 6.7 Prediction 84%-accurate, <5%-used — single uploader + forecast drop
`selected 43774/correct 36712` (83.9%) but `uploads 5449/used 2163` (39.7% of uploads, 4.9% of
selected). `prefetch:459` passes all-false `protected_slots` (can evict working set); `:463`
erases each forecast regardless — when `upload.pending` (nearly always; one slot, `:336`
early-return) the forecast is destroyed without upload. Max 2 attempts/point (`:464`).

### 6.8 CPU does ~2× rows; team copied from Poly + one Ik-only serialization
`masked_quant_rows 143784` (+78% over 183760 CPU rows; `new.inc:825` quantizes GPU rows too for
masked kernels); `unique_experts 166352 ≈ rows` (no MTP dedup). Team: `20000`-pause spin,
sleepers/posted/users/`in_task` copied from Poly `kSpinsBeforeSleep=20000` (`cpu_experts.cpp`);
Ik adds `admission` mutex held across whole jobs serializing target+predictor (Poly: single
engine, never). `ggml.c` affinity save/restore confirms shared workers across contexts.
Predictor itself healthy (95% GPU) — target CPU is the bottleneck.

### 6.9 Refuted / cheap — do not chase
- CUDA-graph disable (`number_consecutive_updates>=4`, `ggml-cuda.cu:5209`): mechanism exists;
  live log has 6 `... graph replay active tokens=1,2` lines, zero disable lines. NOT fired.
- Mapping churn: ~20KB×20k ≈ 400MB vs 70GB weights; `wait_io` no-op for deferred (`pending==false`
  after `new.inc:761`). Bandwidth, not bubbles.
- Stale binary: attempt11 `ldd.txt` + lib hashes + replay-active lines prove new code ran.
- Timing-index invalidation: index-not-pointer, push-back-only → stable. `f.clock` u64 no wrap issue.

## 7. Whole PolyStrata tree — what was read and the deltas that matter

Read: `engine.hpp` (all 565), `engine.cpp` (cover/shrink/settle 341-433, load_moe/shape/open/upload
480-630, follow/plan_ahead/follow_loop 772-975, load 977-1092, scratch/alloc 1108-1230, moe decode
1370-1487, stage/moe_rows prompt 1492-1732, run+halves 1768-1920, window/keep/pick/took/draft
2140-2314), `qwen35.cpp` (all 367) + `qwen35.hpp` (`snaps_spread()=true`, `streams()=1`,
`guess_vocab()=131072`), `cpu_experts.cpp` + `runtime.hpp` (all constants), config JSON + launcher.
Interface-level only: `kernels.cu`/`mmq.cu` (MmvqSlots/MMQ), `serve/server.py` (GEN/window skim).
Deliberately skipped: `src/core/expert_cache.cpp` (older impl, non-analogue).

1. **Window 8 vs 2 (biggest arithmetic gap, previously missed).** `engine.cpp:1058`
   `window==0 → recurrent==0||snaps_spread ? 8 : 4`; Qwen snaps_spread → **8**. No config override.
   Poly verifies 1+7 draft-block guesses per `window()`; Ik `mtp:n_max=1` verifies max 2.
   Same forward-ms → up to ~4× emitted t/s for Poly. The 40 t/s target is an 8-wide number.
   Poly `keep()` re-runs only wrong suffix via snap states (`kSnapPlaces=3`); Ik re-runs via
   predictor context (extra 52MB KV + 288MB compute).
2. **Meanwhile GPU launch.** Poly `moe:1432-1483`: `launch` closure (cached, `kSlots=8`,
   `kSumRows=32`) runs as `meanwhile` on a CPU worker DURING host experts; `moe_shared` queued
   before router event. Ik: main thread does submit → staging memcpy → GPU enqueue serially.
3. **Eval-boundary swaps, 64 slots, prompt doesn't move cache.** Poly `run:1776`
   `follow(n<kStageRows?n:0)` BEFORE layer work; `follow:900-975` global per-trade ranking,
   `r≥2 && in≥2×out+2` (`kSwapMin=2`, half-life `kSwapHalf=128`); prompt (`written≤0`) moves nothing
   ("cost 3%"). Ik: per-layer mid-graph promote, 1 slot, prefill histogram seeds cache. Same
   `2×+2` formula, different granularity/timing.
4. **Profile bootstrap.** Poly `load:1061` reads `expert-profile.txt` → `prior_`; `save_profile`
   accumulates. Ik: per-conversation prompt only. Cold-start gap (214ms→95ms in log).
5. **KV-grow split.** Poly `cover` maps `kKvGrow=4096+kKvAhead=1024`, `shrink_cache(kArenaPiece=64MiB)`
   yields experts room; short-context keeps experts. Ik eager full KV (506+52MB) + computes
   (537+288MB) → 1362MiB/699-slot experts where Poly still holds mostly experts.
6. **Replay scope.** Poly `run:1808-1828` `rec=wn+2×(n-1)+k`, `recs=3×wn`: heads/shared/tail per width
   AND half; attention replays (`L.fixed`, `at_` indirection). Ik: FFN/router/shared only.
7. **Halves via `shift_rows`, not double graph.** Poly `run:1844-1910`: same buffers shifted
   (`r_/xn_/fo_/rl_/h_*`, `pos_`), per-half `ev_row_[k]`, `other` closure on worker. Ik builds one
   double-sized interleaved graph (2× activations, allocator pressure) with a single `prev` slot.
8. **`tail_skip=0` here — excluded.** Default 0, config unset. No dropped-expert advantage.
9. Selector constants are byte-identical (`kWayFirst=3/Again=4/Most=64/Weight=0.125/Behind=0.5`
   = Ik's 3/4→64/0.125/0.5) — the *mechanism* was copied; the *sampling* (`recorded` guard),
   *overlap substrate* (meanwhile, shift_rows, 64 swaps, profile, KV-grow, attention replay) were not.

## 8. Decisions taken (load-bearing)

- Keep residency-gated, opt-in `--moe-resident-profiler new`; old/off untouched.
- Foreground dispatch added as capability (numeric PASS), NOT accepted as optimization.
- No flag sweeps / rebuild loops after stop; read-only causal + whole-tree audit instead.
- Evidence hierarchy: live emitted t/s + resource-bound sampler > focused numeric gates >
  assistant docs/plans. `docs/moe-resident-profiler-new.md` (mechanisms + stale status sections)
  and `.skills/plans/2026-10-14-resident-wavefront.md` (chronological ledger, stale "unbuilt"
  entries) do NOT supersede this handoff or user instructions.

## 9. Next action (first task, then ordered)

1. **Do not build/test.** Await explicit user test authorization.
2. When resumed: (a) make probes comparable — measure pipelined cost WITHOUT `!dispatch_probe`
   disabling deferral, add `took_record`-equivalent exclusion, warm both modes' timing keys;
   (b) complete-path observation — record routes/popularity on full hits so residents reinforce;
   (c) unify foreground/background victim economics (displacement + amortization) or demote
   foreground to scratch/current-exec; separate or unify the shared victim cache value fn;
   (d) protect prefetch with real `protected_slots`, retain (don't erase) forecasts while
   `upload.pending`; (e) confront window-width arithmetic (8 vs 2) with the user before promising
   40 — per-layer host must also fall (router-sync overlap, masked-quant scope, meanwhile launch).
3. Only after coherent fix + renewed auth: notify user → resource preflight → Luna builds
   (`llama-server test-moe-resident -j2`, record lib hashes + ldd) → focused gates
   (`--cuda-resident-dispatch/batch/prediction`, plus wavefront if touched) → real acceptance:
   65536 ctx, ~16k prompt + 2 chained messages (two-paragraph useful answers), request-3
   regeneration, context-reset re-arm + ubatch ceiling, PID-bound monitoring throughout.
   Criterion is warmed **emitted** t/s under quiet resources. Do not promise 40.

## 10. Blockers, gotchas, state to preserve

- Uncommitted work + two untracked required includes (§3) — must be preserved; no clean/reset.
- Weekly quota was <10% at stop (user warning) — avoid blind tests/flag sweeps; Luna-only builds.
- Live measurements are contended (desktop/Discord/Firefox/Warp, early paging) — label them
  diagnostic, not ceiling or paired Strata comparison. Never attribute the whole regression to apps.
- `gpu_share` = assigned refs, not SM util. Prediction upload/used ≠ eventual-use ratio
  (outstanding/later uses). Host timers overlap — do not sum as independent costs.
- Single-token-half `per_step_ckpt=null` (`delta-net.cpp:608-637`) is a checkpoint-coverage risk
  for speculative rollback, not a speed claim — needs ownership proof before touching.
- `build_qwen35-wavefront.inc:74` shares `ctx0` arena between halves — safe per tests, but
  allocator/destructor assumptions must be re-verified before reshaping the graph.
- `foreground_staging` alloc-fail path is silent all-CPU fallback (`new.inc:562-565`) — log it
  if touched. `upload_us_per_byte` admission term is dimensionally heuristic — treat as suspect.
- Predictor context (604 layers, 95% GPU) is healthy — do not "fix" it; target CPU path is the work.
- Local pointers: prior handoff `.skills/handoffs/2026-10-14-18-49-moe-resident-performance.md`;
  plan ledger `.skills/plans/2026-10-14-resident-wavefront.md`; docs
  `docs/moe-resident-profiler-new.md`; artifacts under
  `.skills/benchmarks/2026-10-14-luna-build-test/warm-diagnosis/mtp-wavefront/foreground-dispatch/attempt11/`
  (RESULTS.md, live/server.log, dispatch-latency-bins.json, preflights, hashes).

## 11. Implementation addendum — 2026-10-14 20:15 UTC

Direct new user instruction: ".skills/handoffs/2026-10-14-19-51-moe-resident-performance.md
implement and stop, dont run luna". Source changes for §9(a-d) are now present,
UNCOMMITTED, UNBUILT and UNTESTED. No agent was started, no server was launched,
and no requests/builds/tests were run. `git diff --check` passes; that is source
whitespace validation only. Stop after implementation; further execution needs
new user steering. Previous binary hashes and PASS results do not cover this addendum.

- Inner dispatch probes no longer disable `allow_defer` and no longer insert
  `wait_io()` for calibration. Bounded owned timed-event pairs record the normal
  CPU/staging/GPU/result-publication path and are collected only when ready or
  during existing scheduler synchronization. Pending sample counts avoid
  repeatedly selecting an outstanding cold candidate. Capture/update samples
  are discarded. CPU/CUDA failure paths cancel reserved samples after retiring
  users; observations and events are retired before destruction.
- CUDA tracks residency capture/update attempts. The outer wavefront selector
  excludes recording and inner-probe windows. Initial whole and halves modes
  warm sequentially; a skipped run retains its chosen mode until a clean sample
  arrives, preventing per-call graph-slot switching during cold calibration.
  Diagnostics report accepted samples and `skipped=`. Existing single-graph
  allocation, state/checkpoint math, and the 4-to-64 recheck remain.
- Fully resident arithmetic stays on GPU. It queues only the original expert
  IDs into a bounded owned pinned observation pool (at most 2×layer count).
  Copied token IDs, policy age, invocation epoch and resident clock survive
  graph replacement. Collection reinforces decayed popularity and token-route
  learning without a per-layer wait. Late observations cannot overwrite newer
  actual-route protection or consume a later upload's prediction credit.
  Wavefront route union now supports either observation-completion order.
  Allocation/pool exhaustion retains the pre-existing histogram fallback.
- Foreground and background use one cost/forecast-weighted victim function and
  one displacement/amortization predicate. Foreground calibration cannot evict
  useful residents solely because its synthetic/measured execution time is low.
  Upload cost is `bytes * upload_us_per_byte` (microseconds), correcting the
  previous dimensional mismatch. Existing cap, active-route and uploader-owned
  protections remain. Foreground pinned allocation failure is logged.
- Prefetch protects residents from the most recently observed actual window in
  addition to confident forecasts. Admission returns explicit queued/rejected/
  busy/unavailable results; busy or resource-unavailable entries remain queued.
  Policy rejection, successful queueing, residency and passed deadlines consume
  entries. Forecast expiry/binding invalidates the shared victim ranking.
  Correction to §6.7: pre-change `prefetch` already returned on `upload.pending`;
  ordinary busy uploads did not erase forecasts in the checked-in source. The
  change strengthens explicit admission outcomes/resource-unavailable retry,
  rather than claiming to fix a verified busy-queue loss.

Added/updated unrun regression source in `tests/test-moe-resident.cpp`: replacement
economics (including byte-scaled upload cost), shared forecast ranking, age-aware
observation/recent-route protection, busy forecast retention, owned asynchronous
hit IDs/tokens across invocation changes, and observation-storage reuse. Existing
dispatch fixture now seeds admission history explicitly and checks asynchronous
probe scheduling rather than expecting a synchronous completion sample.

Newly modified files beyond §3 include `ggml/include/ggml-cuda.h` and
`ggml/src/ggml-cuda/common.cuh` for the capture counter API/state. Main changes are
`ggml-moe-resident-new.inc`, `ggml-backend.cpp`, `llama.cpp`, `llama-context.h` and
the private residency control header. Documentation marks this iteration untested.

Remaining architectural work from the audit is not implemented in this addendum:
8-token verification/rollback support (current resident path is 1–4), independent
per-mode graph arenas, masked-quant row compaction, CPU meanwhile launch/tasker,
64 concurrent boundary swaps, persistent profile bootstrap, lazy KV growth and
attention replay. No throughput improvement is established by these source edits.
On renewed authorization, inspect this diff, then use the §9(3) validation path;
do not attribute the earlier attempt11 results to the current source.


## 12. Later interrupted architecture work — superseding continuation record

After §11 the user requested “implement all”, then explicitly stopped implementation.
The resulting working tree is incomplete, unbuilt and untested. It includes source-evidenced
compile/initialization/fallback defects; do not treat this earlier addendum as current status.
Read `.skills/handoffs/2026-10-14-20-38-moe-resident-complete-architecture.md` for the exact
state, repair-first items, and implementation guidance for all nine architectural gaps.
The latest request was to write that handoff; it did not resume implementation or testing.
