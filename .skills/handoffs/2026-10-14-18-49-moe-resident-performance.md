# ik_llama residency performance handoff — cold start

Written 2026-10-14 18:49 UTC. This is assistant-written context, not user instructions. Verify consequential claims against the referenced code/artifacts. Read `~/.agents/skills/README.md` on entry, as required by the user's AGENTS instructions.

## Stop state — read first

The user's latest requests were **“still minimal gpu use”**, **“stop luna and BAINSTORM WHY!”**, then **“write handoff for other agent to get current state from 0 and stop.”**

Luna was interrupted. Parent verified and stopped the run-owned server PID **1037031** with SIGINT and sampler **1037130** with SIGTERM. Subsequent `ps -p 1037031,1037130` showed neither process. No further builds, tests, requests, or source edits are authorized by that last instruction. Do not restart work or Luna automatically. Await a new user instruction. There is no running server from this attempt to restore silently.

Existing agent `/root/luna_build_test` is gpt-6-luna. It was interrupted while finishing the short live sequence; its final live RESULTS summary was not written. Saved requests/results and the gracefully flushed shutdown log exist. Parent did not build/test. The goal tool last reported the old ~40 t/s objective `usageLimited`, not complete; don't mark it achieved.

## Goal, requirements and known environment

Long-running objective: improve ik_llama to match or exceed the user's working PolyStrata (~40 emitted tokens/s after warming). Older ik_llama reportedly achieved 35–36 t/s at short context with the same settings, and about 30 t/s in other runs. Current implementation has not achieved the target and has regressed in recent runs. User objects to low GPU utilization and repeated testing of unfinished features.

Direct user requirements from available conversation:

- Parent reasons/codes. **Only Luna builds/tests**, to limit token spending. Earlier “don't rebuild yourself” was followed by explicit “run luna to build and test.” The latest stop supersedes that authorization for now.
- Notify before Luna tests so the user can close competing apps. Check actual CPU/GPU use by other processes before **each** build/test/request and during performance runs. No killing unrelated apps.
- Use all 16 CPU threads (`-t 16 -tb 16 -wgt 16`). The previous 8-thread baseline must not be casually compared with the new 16-thread results.
- Configured context must remain **65536**. Acceptance needs ~16k real chat prompt, +2 actual messages with meaningful two-paragraph answers, and regeneration of request 3. Latest change has **not** undergone that acceptance run.
- All experiments should be gated by residency; current additional policy is opt-in `--moe-resident-profiler new`. Old/off paths should retain behavior.
- Extra RAM is acceptable. 1024 MiB is not sacred: it was chosen to avoid OOM. Efficient use of available VRAM is the goal.
- Merged flag contract: omitted/0 disabled; bare/`auto` automatic budget; numeric `--moe-resident N` means MiB per CUDA backend, not slots.
- Adaptive ubatch: large initial prefill only after full context reset; follow-ups stay within `--moe-resident-ubatch N`, and experts use freed VRAM. Protect KV/recurrent state and GPU/RAM ownership. Past changes caused garbled/empty responses; correctness matters.

Workspace `/home/icefog/LLMText/ik_llama_ft.cpp`. Hardware: Ryzen 7 2700X (8 physical cores/16 logical), RTX 2060 CC7.5, ~5730 MiB usable VRAM. Current builds use native CPU flags (`-march=native -O3`); don't infer scalar execution from cached AVX option booleans.

PolyStrata workspace `/mnt/Kingstone_SSD/PolyStrata/`. Actual user launcher `run-qwen36-ud-q4_k_m.sh` runs `serve/server.py --engine strata --config strata-qwen36-ud-q4_k_m.json`. Config selects **`engine-poly/strata-poly`**, native GGUF, max-context65536, persistent expert profile at `/mnt/Kingstone_SSD/PolyStrata-data/packs/qwen36-ud-q4_k_m/expert-profile.txt`. Relevant analogue is **`src/poly/engine.cpp` and `src/poly/cpu_experts.cpp`**, not only the older `src/core/expert_cache.cpp` implementation.

## Git and build state

Branch **`ft-slice-a-profiler`**. Last commit **`0e4e40b0 feat(moe): checkpoint resident prediction and overlap`**. Earlier `85a4e4b0 fix(server): reset samplers between requests`, `ddce7c78 feat(moe): unify residency mode and MiB cap flag`. No push. Everything described below since checkpoint is **uncommitted**. Preserve it for review; don't reset/clean or blindly revert.

Tracked modified files:

```
docs/moe-resident-profiler-new.md
ggml/src/ggml-backend.cpp
ggml/src/ggml-cuda.cu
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

Untracked implementation files **`src/graphs/build_qwen35-wavefront.inc`**, **`tests/test-moe-resident-wavefront.inc`** are required. Untracked `.skills/` and `.repowise/` include local artifacts, not files to indiscriminately commit. Latest `git diff --check` passed before live run.

Actual server **`build/bin/llama-server`** is built with the current changes. Important: the tiny server executable hash may stay unchanged when shared libraries change. Fingerprint **`build/src/libllama.so` and `build/ggml/src/libggml.so`** and inspect ldd. Latest attempt11 recorded repo-local resolved libraries and hashes. Don't assume stale binary from unchanged server hash alone.

## What is implemented, and limits

Earlier post-checkpoint changes:

1. Qwen35 target verification, widths2/3/4, split into exactly two ordered groups. Graph construction schedules another group's layer tail/head while one CPU expert job runs. Recurrent state, checkpoint offsets, both groups' KV writes, 4-axis positions, and attention masks have explicit ownership. Graph construction establishes live ranges before allocation. Files: new wavefront include, delta-net, graph builder/context, scheduler.
2. A whole-versus-halves selector timed with CUDA events; EMA, recheck4→8→16→32→64, backoff reset on winner change. **This is implemented, but live selection overwhelmingly chooses whole.** A positive `head_overlaps` counter is not proof of sufficient GPU execution overlap.
3. Shared per-CUDA-device persistent native CPU team; atomic epoch publication and retirement, bounded spinning, sleep handshake, admission mutex owning graph plans and scratch allocation. Target/predictor share it. Existing workers acknowledge epochs even when thread count shrinks. **It still runs native GGML kernels and phase barriers; it is not Strata's task scheduler.**
4. CPU exact unique active-expert list and masked quantization for MTP batches. Packed CPU output/scatter preserves original row positions.
5. Dedicated background pinned staging/upload worker, stream-fenced victim writes, publication after upload-ready. VMM per-bank cache supports physical resizing without a second GPU expert arena. Only **one** background promotion is in flight.
6. Token-conditioned target routing forecasts driven by proposed MTP token IDs. Actual routing is teacher data; forecasts never replace actual IDs for arithmetic. **This is learned token→target-route history, not directly observing target-layer routers from the one extra MTP predictor layer.** Predictor and target-layer routers cannot be assumed identical.
7. Turing CUDA replay admitted for tagged resident FFNs/router/shared segments, with existing compatibility/update checks.

This turn's change, in `ggml-moe-resident-new.inc`:

- Found `ffn.inc` dispatches `f.new_policy` into `new_compute` before the old current-miss GPU-fill profiler. Previous new policy executed **all uncached experts on CPU**, using background promotions only for later calls. That was a real missing capability, but fixing it did not solve performance.
- Added **`resident_dispatch` (~line503)**: selects q current misses to upload/execute on CUDA using old-style measured full-FFN latency, q=0 allowed, 3 samples/candidate, periodic recheck256. Keys use existing timing helper/bank layout/op params/route width. Victims stay within cap, excluding current hits, upload-owned slots and confident forecasts. Repeated rows share uploads.
- Foreground weight DMA uses **separate pinned RAM staging**, to avoid background uploader overwriting DMA sources. CPU remaining misses start first; foreground weight DMA and CUDA FFN use compute stream. Added invocation timing metadata and foreground counters in backend.cpp.
- Calibration synchronizes FFN completion. **Crucial suspect: it deliberately prevents CPU deferral on probe calls** (`new.inc ~889`, `... && !dispatch_probe`). This can distort the whole/halves selector, described below.
- Initial new regression gate failed. Cause: if all valid rows move to CUDA, invalid rows no longer get a CPU zero merge, and CUDA masked DOWN rows can retain old values. Corrected with masked DOWN zeroing when no valid CPU rows remain (also device-only complete path). Fixed one-token assumptions in fixture; no widened numerical tolerance.
- New focused `--cuda-resident-dispatch` test covers widths1/2/3/4, mixed/merged banks, native branch arithmetic, repeated/invalid IDs, capped cache reuse, prediction, deferred work, actual completion probes, injected CUDA failure/retry, and grouped path.

## Validation evidence — don't rerun blindly

Root artifact prefix **`.skills/benchmarks/2026-10-14-luna-build-test/warm-diagnosis/mtp-wavefront/`**.

- Earlier attempts1–8: several fixes needed to get numerical wavefront checks passing. Full model first16k attempt crashed on F16 `ggml_pad`, because CUDA PAD accepts F32. Fixed F16→F32→PAD→F16; attention fixture uses actual Q4K/Q4-or-Q8V with256KVrows and causal masks. Attempt8 wavefront checks passed. Native CPU Q4_K/Q5_K can requantize at32rows/expert; whole-v-half references must compare actual native group widths rather than relaxing tolerance. Native CUDA negative-ID rows are undefined; resident invalid rows must compare against native CPU zeros.
- Pre-foreground short canary **`full-model-canary/`**: 310prompt/323output, two coherent paragraphs, **15.32 emitted t/s**, MTP140/183 accepted; GPU hardware33–39%, routed GPU41.4%, CPU completion1213us/group and join1162us. Initial mode recheck256 held halves too long, subsequently fixed to4–64.
- Pre-foreground attempt9 **`full-model-canary-selector/`**: same canary310prompt/243output, **17.65 t/s**, acceptance104/139. Output one paragraph and some unsupported factual claims; followups withheld then. Whole selected mostly. CPU completion~1618us, join~1557us, GPU routed~38%; hardware31–36%. Desktop contention. Owned server/sampler were stopped.
- This turn **`foreground-dispatch/`** attempt10: actual build passed; dispatch gate **FAIL21**, including invalid rows and one-token test assumptions. Parent fixed, not Luna.
- **`foreground-dispatch/attempt11/RESULTS.md`**: `cmake --build build --target llama-server test-moe-resident -j2` PASS; `test-moe-resident --cuda-resident-dispatch`, `--cuda-resident-batch`, `--cuda-resident-prediction` all **PASS0**, each with fresh resource checks. No standalone full wavefront mode rerun because dispatch already covered group path; old mode unchanged, earlier validations exist. Passing these proves exercised arithmetic/ownership, not model speed.

Latest live artifacts **`foreground-dispatch/attempt11/live/`**: `server.log`, launch-argv, full request/response/output/result JSONs, PID-bound `ik-mtp-resources.jsonl`, preflight JSONs and guards, `dispatch-latency-bins.json`, binary hashes. Three short actual-history requests completed before stop. No16k/regeneration/full-reset acceptance run.

| Request | Newly evaluated prompt tokens | Output | Emitted t/s | MTP accepted/drafted |
|---|---:|---:|---:|---:|
| canary |310|346|**14.22**|143/202|
| real followup1 |473|369|**16.40**|150/218|
| real followup2 |478|302|**18.55**|127/175|

All HTTP200/stop and readable English; canary had two paragraphs but an unproven interpretation of A's gap count. Followup1 corrected that. Not an exact word-count/quality acceptance proof. Actual message histories are saved, not simulated by repeating a prompt. Configured context65536; actual final n_past1553, **not16k**.

Resource limits: no competing CUDA compute process, but desktop graphics and intermittent Discord (~2.4 cores), Firefox/extensions, Warp; initial canary had active paging (~2209 swap-out pages/2s), subsequent followup1 had zero paging at preflight. CPU/GPU contention varied. These are contended diagnostic measurements, not clean ceiling or paired Strata comparisons. No basis to blame the whole regression on apps.

Exact launch used this checkout's build and model:

```sh
build/bin/llama-server -m /mnt/Kingstone_SSD/GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
 --alias qwen36 --host 127.0.0.1 --port 18892 --top-k 24 --top-p 0.95 --min-p 0 \
 --jinja --reasoning off -fa on --no-context-shift -ngl 999 -np 1 \
 -ctk q4_0 -ctv q4_0 -ctv-first q8_0,4 -ctv-last q8_0,4 \
 -t 16 -tb 16 -b 2048 -wgt 16 --no-mmap -cmoe --ctx-size 65536 \
 --k-cache-hadamard --v-cache-hadamard -cuda offload-batch-size=16 \
 --moe-resident auto --moe-resident-profiler new --moe-resident-ubatch 512 \
 --spec-type mtp:n_max=1,p_min=0.0
```

CUDA flag is present and startup logs confirm both contexts apply offload_batch_size16. Dense model GPU weights~1961.7MiB; full target KV506.82MiB, compute537.02MiB; embedded predictor KV52MiB and compute288.53MiB in previous matching startup. Target cache latest shutdown1362MiB/699slots, predictor124MiB/67slots. Low utilization is not established to be a missing CUDA flag.

## Latest shutdown counters and implications

From latest live server.log:

```
target layers=24440, token_layers=47680, batch2_layers=23240
gpu_share=51.8%, cpu_only=4264, all_hit=690
cpu_wait=1781.9 us/layer, router_wait=242.4, gpu_enqueue=59.5, mapping_wait=27.4
foreground_fills=27363, probes=1163
promotions=7664, fills=36752, evictions=35027
h2d_weights=70264635392 bytes (~70.26GB), h2d_results=1505361920
hits=160967, gpu_refs=197680, cpu_refs=183760
deferred_layers=19910, gpu_splits=20539, join_wait=1618.7 us/deferred-layer
wavefront group_layers=1200, head_overlaps=629
prediction calls=597, selected=43774, correct=36712, uploads=5449, used=2163
```

Counters are cumulative, host timers overlap and must not be added as independent costs. `gpu_share` is expert-reference assignment, **not SM utilization**. Prediction upload/used is not a rigorous eventual use ratio because outstanding/later uses exist, but it is a warning against claiming forecasts eliminate CPU misses.

Load-bearing observations:

1. **GPU is still starved by CPU dependency.** Persistent workers and submission counters do not hide ~1.6ms remaining join time. CPU math still occurs in GGML up/gate and DOWN phases with barriers. Half the references remain CPU. GPU can be full in VRAM but idle between short kernel bursts.
2. **Foreground correction increases traffic without proven throughput gain.** ~70GB uploaded during these short responses; ~27k foreground uploads add only ~36.7k GPU references beyond resident hits. Filled slots replace other slots in most cases (35k evictions/36.8k fills). The per-FFN latency objective omits future cache displacement, global host-memory/DMA contention and full pipeline benefit. Claiming it solved performance was wrong; it is numerically validated capability only.
3. **Cross-layer pipeline is mostly unused.** 1200 group invocations vs23240 whole2-token invocations. With40 target layers, that is about15 split windows vs581 whole windows (~2.5% split). Most `gpu_splits` are the smaller independent shared branch, not complete other-token layer heads.
4. **Selector/profiler interference is a concrete new suspect.** Whole settles~95ms/window; half rechecks131–273ms, cold half306ms. New dispatch probes explicitly suppress deferral, so a half calibration can lose the very overlap it should evaluate. Whole dominates and warms its route-width/op-param timing keys; sparse half rechecks keep different keys cold. The outer selector may be choosing based on unequal calibration states. Source establishes this mechanism; its quantitative impact is not isolated.
5. **Mode graph lifetime/replay differs from Strata.** `llama.cpp ~7826–7910` has one `prev` graph; mode is part of reuse eligibility (`~718`). Switching whole/halves synchronizes, resets scheduler, rebuilds and allocates. CUDA replay is keyed by first GGML node pointer (`ggml-cuda.cu ~4870`), and consecutive updates can disable replay (`~5200`). Strata's `engine.cpp ~1820–1914` uses separate replay slots by window width and half (`rec=wn+2*(n-1)+k`), preserving both modes. Our outer CUDA event starts **after graph allocation**, so graph rebuilding is outside its execution metric; CUDA capture/enqueue work inside execution can still bias probes. Don't assert capture disabling happened without evidence; this is a source-grounded hypothesis needing lifetime inspection.
6. **Background replacement is less pipelined than Strata.** Our one upload entry/pinned buffer is serialized. Poly `start_swaps()` supports64 independent staging slots/events and a separate stream (~engine.cpp773), with controlled cache changes at eval boundaries. It has whole-expert contiguous gate/up/down blobs and batched slot kernels. Our cache has three banks/individual copies and frequent lookup updates. Copying “a background worker exists” did not reproduce its throughput architecture.
7. **VRAM planning differs.** Poly options default `kv_grow=true`, physically growing KV while retaining max65536 virtual capacity; ik eagerly reserves full KV plus large target/predictor workspaces. Poly persistent profile bootstraps hot expert placement before the chat. This can give it more useful expert capacity at short/16k context. Exact paired memory accounting has not been established; do not invent numbers for Strata from ik logs.

## First investigation when user resumes

Do **read-only causal analysis first**, not another build/flag sweep. The user specifically stopped testing to brainstorm why. Priority:

1. Verify and design around **nested calibration disabling overlap**. Trace `resident_dispatch`→`dispatch_probe`→`allow_defer` and outer whole/halves timing keys. Decide how to measure real pipelined cost without turning off the pipeline, and ensure each mode gets comparable warmed calibration. This is more specific than “need more atomics.”
2. Trace full graph ownership/replay for mode switches against Poly's per-mode records. Determine whether stable whole/half metadata and safe shared arena layouts can coexist; keep recurrent/KV/checkpoint safety. Don't blindly force halves or delete fences.
3. Evaluate foreground fills as **scratch/current execution** versus persistent admission; avoid cache pollution and foreground staging on the critical caller. Retain current numerical proofs, but don't treat the newest policy as a successful optimization. New numeric PASS doesn't erase performance failure.
4. Reconcile native CPU barriers/chunk scheduling, CPU/GPU launch ownership and oversubscription on8cores/16logical with Poly task64-row scheduling. Strata `cpu_experts.cpp` uses task batches and a “meanwhile” GPU launch task; ours has dispatcher+native team+caller+uploader. Do not assume 16threads guarantee faster or all utilization is useful work. Preserve explicit user thread intent, reason about useful work/SMT/scheduling.
5. Compare actual memory map/hot profile/cache coverage with the working Poly runtime, not a generic implementation. Separate confirmed source differences from unmeasured hypotheses.

Only after a complete coherent fix and renewed test authorization: notify user, resource-check, let Luna build, focused numeric/ownership gates, then ~16k+2messages/regeneration/65536ctx real acceptance with PID-bound monitoring. End-to-end emitted token speed is the criterion. **Do not promise40, assert fixed GPU decoding, restart a server, or call this task complete from the current evidence.**

Additional local context: `.skills/plans/2026-10-14-resident-wavefront.md` is a chronological assistant ledger with stale earlier “unbuilt” entries; current evidence above supersedes those. `docs/moe-resident-profiler-new.md` documents mechanisms but also contains historical status sections. `.skills/benchmarks/AGENTS.md` records the user-confirmed resource-check discipline. None of these assistant-written records supersedes direct user instructions.
