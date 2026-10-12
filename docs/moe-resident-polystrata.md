# MoE residency: PolyStrata comparison and unified CLI

Source review on 2026-10-11: ik_llama `a59f30e2`, local PolyStrata `03108653`.
The reported Qwen 35B A3B rates are approximately 40 tokens/s after 2–4 messages
in PolyStrata and 30 tokens/s in this fork. These are user observations, not
measurements made in the initial review, which involved no builds, tests, or
benchmarks. Later authorized diagnostics and Luna-owned builds/measurements
are recorded below. The target of approximately 40 tokens/s after 2–4
conversation messages was reached in two short-context fresh-server runs, within the
configured 1024 MiB expert-cache cap. Pooled server decode throughput over
their six warm turns was 40.36 tokens/s; client throughput including request
and prefill time was 36.84 tokens/s. This is not a guaranteed 40 tokens/s floor.
Those runs retained at most 1,164 tokens and do not establish parity with
PolyStrata at 16k. The user's subsequent 2026-10-12 acceptance workload is a
roughly 16k-token initial prompt followed by two messages, with 65,536 configured
context. Direct engine comparisons and further residency-gated changes are
under investigation; the long-context parity target remains unproven.
The user has clarified that 1024 MiB was an OOM workaround, not a required
cache size. The current target is safe and efficient VRAM use with that 65k
context, while preserving the meaning of any explicitly supplied numeric cap.

## Unified flag

For applications using the common argument parser, including llama-server and
llama-cli:

| Command | Behavior |
| --- | --- |
| `--moe-resident` | Enable auto hybrid residency with an automatic budget |
| `--moe-resident auto` | Same as the bare flag |
| `--moe-resident 1024` | Enable auto hybrid residency with a 1024 MiB cap per CUDA backend |
| `--moe-resident 0` | Disable residency and clear the cap |
| Flag omitted | Residency remains disabled by default |

Replace `--moe-resident auto --moe-resident-mib 1024` with
`--moe-resident 1024`. Positive numeric values now mean **MiB, not slots**.
The old `--moe-resident-mib` spelling remains a hidden-from-help, explicit-value
alias. It enables auto residency; its legacy `0` value means an automatic
budget, whereas `--moe-resident 0` disables residency. Each occurrence replaces
the previous residency mode and cap, so the last occurrence wins. In particular,
do not append `--moe-resident auto` after a numeric cap unless intending to
restore the automatic budget.

The internal/public context fields and scheduler APIs retain their existing
representations: `moe_resident = -1` selects auto, `moe_resident_mib` holds the
cap, and programmatic positive slot counts retain their legacy meaning.
llama-bench has a separate parser and does not gain residency flags from this
change.

## Residency inside the same cap

The initial follow-up implementation changed eligible complete-FFN auto decode
without adding another GPU weight allocation. At that stage, the cache planner,
slot geometry, MiB cap, reserve, and CPU/GPU result merge were unchanged.
The subsequent long-context work below changes the capacity bound and reserve.

- Each eligible layer records unique valid expert routes in a bounded host-only
  score table. Scores halve over 128 visits to that layer. Each entry contains
  a float and a 32-bit epoch: 8 bytes on the supported platforms, approximately
  82 KiB for 10,496 entries, plus per-layer vector overhead and short-lived
  host selection vectors. There is no route history growing with conversation
  length and no second host copy of expert weights.
- Current hits are protected. The profiler chooses the actual number of GPU
  misses as before. Misses with higher recent scores get those GPU executions.
- Upload destinations prefer unused slots, then residents with
  lower recent scores, with LRU as a tie breaker.
- Every immediate GPU upload becomes resident. The earlier transient admission
  implementation overwrote the outgoing resident even when it rejected the
  incoming expert; it then discarded the new mapping as well. That behavior
  was removed after the A/B below showed a regression.
- Pools smaller than two routed working sets (`2 * top_k` complete experts)
  retain the previous LRU policy. Pools too small for the existing minimum
  working set retain the existing CPU fallback.

The existing route-ready stream wait completes prior GPU reads before slots
are reused. Duplicate route rows count once for hotness but retain their
separate result rows. Bank pointer/data changes reset the affected layer's
scores, and epoch wrap resets its score table.

Startup labels the measured memory `free_before_reserve`. Shutdown reports
`promotions`, `staging_bytes`, and `score_bytes`; the last field counts
allocated score-table capacity, excluding vector objects and selection scratch.
`fills` counts persistent admissions. Profiler logs call the selected work
`gpu_misses`.

Luna owns builds and runtime validation; the main agent owns production code.

### Diagnostic comparison of cache policies

The source supports `GGML_MOE_RESIDENT_POLICY=lru|adaptive|background`.
The default is `lru`, based on the measured comparisons below.
`lru` skips score observation and frequency ordering: GPU uploads become resident immediately, and victims
are chosen by the old LRU rule. Additional adaptive selection vectors remain
unallocated in LRU mode. The cache startup message prints `policy=...`.
Change the environment before starting the server; it is not a per-request
setting. `adaptive` uses frequency ordering and retains every immediate upload.

`background` runs existing cache hits on GPU and misses on CPU. At most one
promotion is in flight. It selects an unreferenced victim and tests
`incoming >= 2 * victim + 2` before removing a resident. Empty slots bootstrap
without this threshold. One pinned host buffer holds at most one complete
expert, approximately 2 MiB for this model; a dedicated upload stream performs
DMA without blocking the compute stream. Loading slots are excluded from
lookups and replacement. The scheduler publishes a mapping only after upload
completion, validates bank identity, and drains uploads before cache release,
scheduler synchronization, or destruction. All promoted weights occupy slots
inside the existing allocation. Measurements below found this experimental
policy slower than LRU, so it remains opt-in.

The user subsequently authorized running the fork for debugging and specified
that rebuilds must be performed by the user. Four requests to the existing
idle server used a 36-token prompt, greedy sampling, and a 1024 MiB cap with
the supplied six-thread launch settings. Decode-only server timings were
30.50, 32.12, and 31.89 tokens/s for three 256-token requests, and 31.66 tokens/s
for a 1024-token request. Generated text differed between requests: these are
observations, not fixed-token replay comparisons. The user confirmed that the
older build reached 35–36 tokens/s with the same settings and little context;
the new observations therefore do not clear the reported regression.

An 18-second user-space CPU sample profile over the short requests attributed
about 78.19% of samples to quantized matrix kernels, 0.22% to `exp2`, and 0.64%
to the complete-FFN scheduler function itself. These are shares of sampled CPU
work, not wall-clock or GPU execution time. They identify CPU expert work as
a major workload but do not establish wall-clock bottlenecks on their own.

Luna subsequently rebuilt and measured sequential servers with the exact user
flags, 36 prompt tokens, 256 generated tokens, and one warmup per policy:

| Implementation | Measured decode tokens/s | Mean |
| --- | --- | --- |
| Original adaptive transient admission | 31.535, 29.909 | 30.722 |
| LRU in the first comparison | 34.426, 32.898 | 33.662 |
| Corrected adaptive, every upload retained | 32.168, 32.400, 32.063 | 32.210 |
| LRU in the second comparison | 33.193, 33.819, 33.321 | 33.444 |

Both policies allocated 525 slots / 1022 MiB. Corrected adaptive had 10,224
fewer hits and 33.37 GB more weight H2D traffic over the four total requests
than LRU in the second comparison. Frequency replacement therefore remains
opt-in. These short, repeated-prompt runs isolate cache behavior; they do not
establish speed in a growing conversation. Reports and source snapshots are
under `/tmp/ik-moe-ab-20261011-201631/` and
`/tmp/ik-moe-ab-fix-20261011-202844/`. No user server was stopped.

Eligible complete-FFN routing now handles contiguous verification windows of
1–16 tokens. IDs, CPU/GPU masks, pinned DMA scratch, and row merge cover all
`top_k * tokens` routes. The graph packs the strided top-k view for small
windows. Timing samples are separated by token count and cover batched unique
miss counts. The profiler limits uploads to `top_k` and to unprotected cache
slots, allowing cold verification workloads to fill the cache while retaining
all current hits. CPU kernels already group rows by expert, reusing weights
across tokens. Background mode can promote experts from these batches as well.
Larger prompt graphs retain their existing execution path. The embedded MTP
context disables its independent residency when the target has a finite cap,
preventing a second scheduler from allocating another cache with that cap.
Its physical microbatch is limited to 32: larger warmup batches still use
normal `llama_decode` microbatch slicing. This reduced the observed draft
compute reservation from 1467 MiB (OOM on the supplied launch) to 30.56 MiB.
`--cpu-moe` now includes embedded predictor expert banks; a partial
`--n-cpu-moe N` retains its previous main-layer selection.

The MTP host-output buffer now reserves vocabulary rows only for requested
logits and reserves full-batch hidden rows separately. The redundant startup
allocation of `n_vocab * n_batch` logits in both target and predictor contexts
was removed. This avoids turning a small hidden-state requirement into several
GiB of pinned host memory. State restoration still has full hidden-row
capacity. For an unsplit Qwen35MoE output/norm, target MTP prefill publishes the
full normalized hidden tensor and selects requested rows before the vocabulary
projection. All-row verification and split-output paths keep their existing
behavior. On the actual Qwen GGUF with CPU placement, a 20-token prompt split
into seven microbatches produced identical selected logits and all 20 hidden
rows compared with requesting all logits. A fresh-context state roundtrip
restored both exactly. CUDA numerical details and subsequent RAM observations
are recorded below; worst-case graph reservation is unchanged.
Hidden readback also runs for prompt microbatches requesting zero logits:
these rows are still required to warm the predictor in token order. Previously
only microbatches requesting logits contributed hidden rows, leaving the
leading part of a long prompt's captured feature array incorrect.

Hybrid CUDA isolation found exact hidden rows and exact state restoration at
microbatch 3. At microbatch 32, selecting only the last vocabulary row kept
hidden rows exact but changed logits slightly: max absolute difference
0.00261 and normalized RMS error 0.000214 (NMSE approximately 4.57e-8).
This fails the initial per-element `1e-3 + 1e-3 * abs(reference)` check for
377 of 248,320 logits, so CUDA logits are not claimed bit-identical. The
retained regression uses this repository's existing backend-comparison NMSE
limit of 1e-7, with finite/size checks, while keeping exact checks for hidden
rows and state restoration.

Changing the CUDA microbatch from 3 to 32 also changed the **unchanged
all-logits path** much more (logit RMS-relative error approximately 0.0333,
hidden RMS-relative error 0.0673; last-token argmax agreed). That is a separate
batch-arithmetic diagnostic, not evidence that output selection caused those
differences and not a passing cross-microbatch equality claim. CPU placement
matched across the examined microbatch sizes. The numerical cause of the
CUDA batch-size difference is not established by this investigation.

Focused Luna-owned CUDA tests cover a four-token window with duplicates,
masked routes, mixed CPU/GPU rows, completion before reuse/teardown, bank
identity invalidation, and bounded host staging/cache allocation. Both Q4_0
and Q4_K UP/GATE with Q5_K DOWN passed before the batched-profiler extension.
Later focused `--cuda-batch-lru`, `--cuda-background`, `--cuda-profiler`, and
`--cuda-layout` runs passed. The cold LRU batch case verifies cache population,
mixed numerical results, and protection of all current hits when slots are
scarce. A DOWN→view→consumer regression verifies split boundaries across views.

Real multi-shape MTP runs exposed a separate scanner ownership bug: graph
arenas reuse addresses, so an old task's UP pointer can now identify another
layer's current DOWN. Testing pointer presence alone falsely rejected a
duplicate layer and erased part of another FFN pair. The scanner now checks
that the map entry belongs to the same task. Decode and encode propagate
scheduler failures before extracting output. Backend failures return -4;
cancellation keeps -3, and the server reports a backend error rather than
silently treating a failure as cancellation. A run with `invalid complete-FFN
split pair` messages is invalid performance evidence even if HTTP responses
were returned; the intermediate split-view run was discarded on that basis.
The deterministic `--cuda-scan-collision` regression passed for both a stale
cross-layer address collision and a real repeated layer.

Background mode measured 31.638, 30.030, 29.891 tokens/s (mean 30.519), slower
than LRU. Across warmup plus three requests it transferred 2.209 GB of weights
with 1155 promotions, but CPU references rose to 198253 versus LRU's 128191.
Reducing PCIe traffic alone did not improve throughput. Its staging allocation
was 2,041,344 host bytes; resident weights remained 525 slots / 1022 MiB.

A four-turn growing-context LRU run measured server decode rates 34.517,
33.516, 33.496, 32.804 tokens/s, and client rates including request/prefill time
32.150, 31.320, 31.396, 30.660. Retained context grew to 1165 tokens; RSS rose
from 20.5 to 21.2 GiB. This run did not show a warm-turn speedup.

The first working MTP run accepted 77.6% of drafts, but the strided route IDs
prevented verification residency and reduced performance. Packing IDs removed
layout rejection, exposing a separate cold-batch issue: hit-only execution
never populated the cache when every generation call had two tokens. The
expanded batch profiler above addresses that issue. MTP results predating
these fixes do not establish the performance of the final implementation.
Artifacts for these runs are under `/tmp/ik-moe-background-20261011-203533/`.

After the scanner and batch fixes, a clean four-turn MTP conversation used
`--spec-type mtp:n_max=1,p_min=0.0`, the user's original six generation and
twelve batch threads, and actual sampling (`temperature=0.6`, `top_k=24`,
`top_p=0.95`, `min_p=0`, seed 42). Each answer contributed 256 tokens and was
included in the next prompt. Retained context grew 291 → 583 → 872 → 1164
tokens. Turns 2–4 measured server decode rates **37.80, 37.08, 37.68 tokens/s**
(mean **37.52**); client rates including request/prefill time were
**34.80, 34.61, 34.89** (mean **34.77**). MTP acceptance was 71.6%, 72.8%,
and 68.2%. There were no invalid split or graph-compute failures.

The cache remained 525 slots / 1022 MiB. Peak sampled GPU use was 5604 MiB;
observed process RSS was approximately 26.4 GiB. MTP therefore has a material
host-memory cost beyond the small residency metadata/staging buffers.
The report and exact requests are in
`/tmp/ik-moe-background-20261011-203533/scanner_collision/MTP_GROWING_REPORT.md`.
This is valid progress toward the goal, not a 40 tokens/s result.

A self-growing repeat with only `-tb 6` changed measured turns 2–4 at
38.15, 39.71, 40.79 server tokens/s (mean 39.55), and 34.78, 36.22, 36.76
client tokens/s (mean 35.92). Prompt work remained incremental (37, 34,
37 tokens), and retained context reached 1164 tokens. This is a modest
one-run improvement, not proof of a stable 40 tokens/s result. Observed RSS was
approximately 26.3 GiB; the expert cache remained 1022 MiB. Evidence is in
`scanner_collision/tb6_self_growing/` under the artifact directory above.

The earlier `tb6_variant/` and `nmax2_variant/` runs replayed saved prompts
containing another run's answers. Their generated answers differed, so later
prompts lost prefix reuse. They are replay diagnostics, not valid warm
conversation comparisons. In particular, the first six-thread replay's slow
client rate cannot be attributed to thread count: turn 2 reprocessed 328
prompt tokens rather than the baseline's 37. The two-token replay also hit
a CUDA temporary-allocation OOM during full prompt reprocessing; that is a
real memory-headroom limitation, even though the workload was unsuitable
for the warm-conversation comparison.

After the host-output allocation fix, a self-growing `-t 8 -tb 8` MTP run
measured turns 2–4 at 38.98, 40.09, 38.34 server tokens/s (mean 39.14) and
35.61, 37.00, 35.22 client tokens/s (mean 35.94). Context and prefix reuse
were confirmed, and no split/graph errors occurred. The post-run RSS sample
was 21,547,528 KiB (**20.55 GiB**), versus 27,556,380 KiB (**26.28 GiB**)
in the earlier six-thread MTP run, a **5.73 GiB** reduction. These RSS samples
were taken after requests, not continuously sampled process peaks. Sampled
GPU use peaked at 5645 MiB; residency remained 525 slots / 1022 MiB.
Artifacts are in `scanner_collision/t8_tb8/`.

The first layout-grouped MTP conversation, with `-t 6 -tb 6`, measured warm
turns 2–4 at **41.42, 40.45, 40.70 server tokens/s** (mean **40.86**) and
37.85, 36.69, 36.88 client tokens/s (mean 37.14). It kept actual prefix reuse,
reached 1164 retained tokens, and logged no invalid split or graph errors.
The grouped allocation contained 519 entries of 1,902,080 bytes and 42 entries
of 2,041,344 bytes: **561 complete experts / 1023 MiB**, within the 1024 MiB
cap. Shared geometry held 525 experts / 1022 MiB. This is approximately 6.9%
more expert entries without increasing the configured cap. Post-run RSS was
approximately 20.7 GiB; sampled GPU use peaked at 5644 MiB. The exact run is
in `scanner_collision/grouping_layout/`.

An identical fresh-server confirmation measured turns 2–4 at **39.97, 39.53,
40.12 server tokens/s** (mean **39.87**) and 36.50, 36.41, 36.76 client
tokens/s (mean 36.55 using unrounded measurements). The same incremental
prompts and retained context were confirmed, with no invalid split or
graph-compute failures. It again allocated 561 experts / 1023 MiB. Post-run
RSS was 20.72 GiB and sampled GPU use peaked at 5665 MiB.

Across the six warm turns, arithmetic mean server throughput was 40.3659
tokens/s; pooled throughput (total emitted tokens divided by total decode
seconds) was **40.3570 server tokens/s** and **36.8423 client tokens/s**.
This meets the practical approximately-40 decode target in these conversations,
without establishing a 40 tokens/s floor or parity across other workloads.
The repeat artifacts are in `scanner_collision/grouping_layout_repeat/`.
The complete validation record, flags, source/binary hashes, and focused test
results are in `scanner_collision/final-validation-record.md`.

### Reproducing the measured configuration

Relative to the user's launch, change `-tb 12` to `-tb 6` and add layout
grouping and one-token MTP. LRU is the default; the environment below makes
that choice explicit. The benchmark used localhost port 8081 to avoid the
user's server; the following command uses the user's host setting.

```bash
GGML_MOE_RESIDENT_POLICY=lru ./build/bin/llama-server \
  -m /mnt/Kingstone_SSD/GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  --alias qwen36 --host 0.0.0.0 -t 6 -tb 6 \
  -ctk q4_0 -ctv q4_0 -ctv-first q8_0,4 -ctv-last q8_0,4 \
  --k-cache-hadamard --v-cache-hadamard --jinja -fa on \
  --no-mmap --no-context-shift \
  --top-k 24 --top-p 0.95 --min-p 0 --temp 0.6 \
  -ngl 999 -np 1 -b 3072 -ub 1536 --ctx-size 65536 -cmoe \
  --moe-resident 1024 --moe-resident-grouping layout \
  --spec-type mtp:n_max=1,p_min=0.0
```

Each four-turn validation conversation generated 256 tokens per answer,
used sampling seed 42 and prompt caching, and included its own answers in
later prompts. Turn 1 warmed the process; turns 2–4 formed the reported
measurements. The cap constrains resident expert weights, not total GPU
memory: model tensors, KV cache, graph buffers, and temporary allocations
also consume VRAM. The draft compute reservation and host output buffers
were reduced, but the main worst-case graph reservation was not reduced.

The retained model-backed output/state check is a manual target rather than
a default CTest, because it requires a local MTP-capable GGUF:

```bash
./build/bin/test-mtp-output \
  /mnt/Kingstone_SSD/GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --gpu
```

Luna built the production server and focused test targets, ran the checks
recorded above and in the final validation record, and stopped all servers
and samplers it started. The final test-only input-bound guard was rebuilt
successfully after the model-backed checks. No full test-suite claim is made.

## Interaction with expert prefetch

`--prefetch-experts` warms mmap-backed expert pages in system RAM using a
worker pool; it does not allocate another GPU expert cache. The MiB residency
cap does not constrain this OS page cache. Prefill lookahead can read whole
banks for several upcoming splits, so RAM pressure and storage/CPU bandwidth
can still increase. Automatic prefetch concurrency is capped at eight workers.

Source inspection found a compatibility bug in the baseline scheduler:
complete-FFN nodes retain host weight banks, so the ordinary prefetch scan
mistook them for host-computed nodes and read their device-side expert IDs
directly. The scan now skips these nodes. Their complete-FFN path enqueues
prefetch after its existing route-ready copy and synchronization, using the
existing host ID scratch. It warms CPU misses and selected GPU uploads, skips
resident hits, and restores the CPU mask before starting the worker. No extra
VRAM or host scratch allocation is introduced by this fix. CPU kernel hooks
remain idempotent with these enqueues in the same scheduler pass.

Prefetch waits remain tensor-wide, and additional workers/page reads can
compete with CPU expert computation. Compatibility does not establish a
throughput gain. Focused file-backed mmap prefetch and combined CUDA LRU batch
tests passed. The combined case started one worker with registered expert-bank
ranges, enqueued 27 prefetch jobs, and retained correct numerical results.
These small tests establish compatibility, not model-scale speedup; the user's
`--no-mmap` launch has no mapped weights for this prefetch engine to populate.

## What the supplied PolyStrata launcher selected at initial review

`/mnt/Kingstone_SSD/PolyStrata/run-qwen36-ud-q4_k_m.sh` starts `serve/server.py`
with `strata-qwen36-ud-q4_k_m.json`. The JSON selects `engine-poly/strata-poly`,
the Qwen3.6-35B-A3B UD-Q4_K_M GGUF, a 32,768-token context, a saved expert
profile, and `--tail-skip 6`.

On 2026-10-12 the same JSON was inspected again and instead selected a
65,536-token context without a tail-skip argument. Current engine source
defaults tail skipping to zero (subject to `STRATA_ROUTE_TAIL_SKIP`). The
historical configuration below must not be assumed for current comparisons.

Other behavior comes from engine defaults:

- Lookup speculation is enabled with a minimum match length of 3
  (`src/poly/main.cpp`, `Session` and `lookup = 3`). The default verification
  window is 4 when recurrent-state snapshots require it, otherwise 8
  (`src/poly/engine.cpp`, `Engine::load`). A draft block is used if available;
  metadata inspection of the supplied GGUF found one next-token predictor
  layer and its projection, compatible with the inspected engine's draft
  selection. Accepted-token rates in the reported run remain unknown.
- Resident slots are filled from prior plus current routing counts divided by
  complete-expert bytes (`Engine::fill_expert_cache`).
- Cache swaps run through a worker, pinned staging buffers, a separate stream,
  and completion events (`Engine::start_swaps`, `follow_loop`, `follow`). The
  default permits 64 uploads in flight. Recent counts halve over 128 written
  tokens; replacement requires `incoming >= 2 * outgoing + 2`
  (`src/poly/runtime.hpp`, `Engine::follow`).
- Prompt batches do not update these recent scores or schedule new replacements.
  `follow(0)` can still finalize uploads already in flight.
- Cached experts execute on GPU; remaining experts use the CPU worker pool.
  Several verification tokens can reuse an expert's weight rows
  (`Engine::moe`, `src/poly/cpu_experts.cpp`).
- `--tail-skip 6` omits uncached experts ranked seventh or later when every
  occurrence of that expert in the examined token group is that low. Cached
  experts still execute. Remaining router weights are unchanged. This is
  approximate execution and can change the output.

Consequently, the reported rates do not yet isolate a residency advantage.
Tail skipping, accepted speculative tokens, cache state, and context settings
can all affect the difference. The supplied ik_llama launch uses 65,536 context,
six generation threads, twelve batch threads, no speculation, and no tail skip.

The improvement over several messages is consistent with in-process adaptation,
speculative lookup reuse, and warming file-backed expert pages. Profile writes
benefit later process starts: `save_profile()` writes accumulated counts, but
the running cache is not reloaded from that file after every answer. The exact
contribution of each mechanism cannot be established from source alone.

## What the reviewed baseline already implemented

The relevant auto-decode implementation is
`ggml/src/ggml-moe-resident-ffn.inc`, not just the older bank caches in
`ggml/src/ggml-backend.cpp`.

- It caches complete `(layer, expert)` gate/up/down entries and reads resident
  GPU weights directly by remapping route IDs to slots. Resident hits do not
  require the legacy path's per-expert D2D weight copy.
- It starts a CPU worker before GPU uploads/compute, runs the two complete FFN
  projections on each side, and merges rows in their original order.
- Its latency profiler chooses `q`, the number of current misses uploaded into
  persistent slots and run on GPU. Other misses run on CPU. Candidates receive
  three timing observations and are revisited periodically.
- The default profiler requires at least one fill when misses and usable cache
  exist. `--moe-resident-profiler new` already permits `q = 0`; its throughput
  effect is unmeasured here.
- Replacement protects current hits, prefers empty slots, then evicts the
  oldest `used` clock. Default grouping uses a shared pool across layers;
  optional layout grouping partitions it by compatible bank layout.
- Before the 2026-10-12 long-context changes, final complete-cache budgeting used free VRAM minus
  `max(256 MiB, free / 8)`, then applies the configured cap. The older `free/10`
  bootstrap budget does not describe this final allocation. Planning also
  bounds slots by a target of two routed working sets.

There are two corrections to the supplied analyses:

1. `ggml_backend_synchronize(gpu)` resolves to
   `cudaStreamSynchronize(cuda_ctx->stream())` in `ggml/src/ggml-cuda.cu`.
   It is a host wait on the current stream, not `cudaDeviceSynchronize`.
   Replacing it with an event recorded at the same point would wait on the same
   preceding work; that alone does not establish a speedup. A pipeline change
   must actually make useful CPU work ready sooner or queue independent GPU
   work after the event to create an overlap opportunity.
2. `candidate-nodes` and `qualified-events` accumulate across graph scans,
   including prompt graphs rejected by decode-only shape checks. Their ratio
   does not establish the percentage of generated-token FFNs taking the fast
   path. Qualified-event accounting also precedes some later rejection checks.
   The previously cited roughly 21% coverage claim is not supported by those
   aggregate counters alone.

## Remaining performance work

These changes must be judged against measured warm conversation speed.
Implementation alone does not establish an improvement.

| Priority | Addition | Why it fits the current code | Limit or tradeoff |
| --- | --- | --- | --- |
| 1 | Hybrid verification batches plus existing MTP | Implemented and numerically checked; with six batch threads and layout grouping, two warm conversations pooled 40.36 tokens/s | One-token drafting worked better than two here; results vary with workload |
| 2 | Use exact cache layouts | Existing `--moe-resident-grouping layout` held 561 experts / 1023 MiB versus shared geometry's 525 / 1022 MiB | Partitions capacity between layouts; the measured benefit is model-specific |
| 3 | Background replacement with gain threshold | Implemented and checked as an opt-in policy; avoids synchronous GPU-miss uploads | Measured 30.52 tokens/s, slower than LRU; retain as experimental |
| 4 | Persist model-specific routing counts | Proposed; PolyStrata seeds from historical use per byte | Primarily improves startup, while the current goal is warm steady state |
| 5 | Two-half verification pipeline and physical KV growth | Proposed; PolyStrata overlaps independent token groups and commits KV pages on demand | Requires broader lifetime/dependency work and hardware support checks |

Saved profiles should contain routing scores rather than slot addresses and
must validate model identity, expert counts, and tensor/quant geometry. A
mismatched or corrupt profile should produce a cold start. The simple text
profile in the local PolyStrata engine is not sufficient model validation to
copy unchanged into a general GGUF runtime.

Tail skipping should remain a separate, explicit approximation if ever added.
It should not be bundled into `--moe-resident` or described as an equivalent
residency optimization. Likewise, copying specialized per-expert kernels is
lower priority than inspecting launch counts: this fork already uses fused
UP/GATE and routed DOWN operations over its resident slot banks.

At 30 versus 40 tokens/s the claimed difference is about 8.3 ms per emitted
token. Source inspection identifies plausible ways to reduce that time; it
does not show which one accounts for those milliseconds. The final grouped
MTP runs establish approximately 40 tokens/s in the examined warm
conversations. Earlier short greedy LRU measurements and these sampled
conversations are different workloads, so they do not establish a clean
percentage improvement or isolate the contribution of every change.

## Controlled 16k comparison, 2026-10-12

The current local launcher uses a 65,536 context and no tail skipping. The
comparison uses the same initial text (16,000 tokens including chat formatting)
and two follow-up questions, with 256 generated tokens per turn, temperature
0.6, top-k 24, top-p 0.95, min-p 0, and seed 42. Each engine retains its own
answers. Thinking-only answers are folded into plain assistant content for
both engines, since the default template otherwise drops old reasoning.
Prompt counts were 16,000 / 16,297 / 16,586 and cached counts were
0 / 15,995 / 16,292. Thus the follow-ups retain the generated answers and
reprocess roughly 300 tokens at the assistant-format boundary.

| Baseline | Warm decode, turns 2 / 3 | Client throughput, turns 2 / 3 | Sampled peak GPU usage | Sampled peak process-tree RSS / PSS |
| --- | --- | --- | --- | --- |
| Current PolyStrata defaults, MTP and lookup enabled | 39.9 / 40.0 t/s | 25.62 / 24.67 t/s | 5,523 MiB | 23.18 / 23.10 GiB |
| Captured ik_llama launch, t8/tb8, no MTP, 1024 MiB residency | 29.75 / 30.52 t/s | 23.10 / 23.98 t/s | 5,474 MiB | 20.30 / 20.20 GiB |

These baselines do not establish ik_llama parity. PolyStrata has substantially
better decode throughput at similar measured GPU usage; its measured host RAM
usage is higher. Their separate GGUF files have identical contents but distinct
inodes, so cold prefill is affected by page-cache competition. The 82.5-second
PolyStrata initial prefill is not an isolated engine-speed result. Earlier
follow-ups that dropped previous reasoning are excluded from this comparison.
Artifacts are under `/tmp/poly-vs-ik-20261012/`, including full launch settings,
requests/responses, process-memory samples, and GPU samples.

The earlier short-context MTP flags, with `-ub 1536`, failed in
`cublasCreate_v2` on the first 16k prompt with approximately 80 MiB of GPU memory
free. That run is a failed configuration, not a speed measurement.

The following source changes are gated by the residency request:

- The complete-cache planner uses the actual model expert count as its
  capacity bound. The previous `2 * top_k * layers` ceiling prevented larger
  budgets from using available VRAM, even when a larger hot set would fit.
- Complete-cache allocation leaves at least 512 MiB for later CUDA resources,
  matching the minimum reserve in PolyStrata's `fill_expert_cache()`. Explicit
  MiB values remain upper bounds; the cache is clamped to available memory.
- Embedded MTP has one residency owner: the target. The predictor does not
  create a second cache in either capped or automatic mode.
- MTP hidden rows have separate reservation from vocabulary rows. Target
  prompt microbatches with no requested logits skip the vocabulary projection
  while preserving all hidden outputs.
- Unsplit Qwen MoE MTP warmup projects, normalizes, rotates, transforms and
  stores only K/V, using the existing KV store helper. This follows PolyStrata's
  `draft_rows()` / `block_rows()` execution. Other layouts retain the full
  attention path and omit the unused warmup FFN/head. Ordinary draft and
  accepted-update calls still compute their required outputs.

Luna's focused cache and CUDA checks passed. The actual-GGUF GPU numerical
check established bit-exact warmup-versus-full sequence KV state (66,316,060
bytes), next draft logits and next draft hidden state. Selected-logit target
execution retained exact hidden rows; logits had NMSE 0 at ubatch 3 and
4.57288e-8 at ubatch 32, with matching top-1. The check caught a dependency-free
alias in the initial zero-logit implementation; dependency-bearing reshapes
fixed it before benchmarking. Cross-ubatch differences are diagnostic only.

For a physical batch of 512, use `-cuda offload-batch-size=16`: the CUDA MoE
offload condition is `batch_size * active_experts >= threshold * total_experts`,
and this model has 8 active out of 256 experts. The existing `-wgt 16` option
also limits startup vocabulary-output reservation while retaining the physical
prompt batch.

Subsequent candidates retain the same 65,536 context and controlled conversation:

| Candidate | Warm decode, turns 2 / 3 | Pooled warm decode | Client throughput, turns 2 / 3 | Peak GPU | Peak RSS / PSS |
| --- | --- | --- | --- | --- | --- |
| Auto residency, layout grouping, t6/tb6, ub512, CUDA threshold16, MTP1 | 38.08 / 35.54 t/s | 36.76 t/s | 25.80 / 25.91 t/s | 5,435 MiB | 23.20 / 23.11 GiB |
| Same, plus `-wgt 16` | 38.55 / 39.56 t/s | 39.05 t/s | 27.12 / 26.24 t/s | 5,478 MiB | 23.19 / 23.11 GiB |
| PolyStrata repeat, same physical GGUF as ik_llama | 39.7 / 45.3 t/s | 42.27 t/s | 24.73 / 26.68 t/s | See run samples | See run samples |

The two ik_llama candidates allocated 1,575 MiB / 864 expert slots and
1,665 MiB / 913 slots respectively. Both retained a 537 MiB target compute
buffer; `-wgt 16` did not reduce that buffer in this workload. Predictor compute
was 1.25 MiB and predictor KV was 52 MiB. Higher host RAM is acceptable to the
user when it improves the result. These measurements still do not establish
decode parity, particularly given the PolyStrata repeat's per-turn variance.
Each PolyStrata repeat uses a private copy of the source-pack routing profile.

Suffix lookup with a seven-token limit failed before requests: its eight-token
recurrent checkpoint allocated 442.5 MiB after cache sizing, leaving inadequate
headroom for the predictor KV and CUDA resources. The same run exposed a
separate configuration lifetime bug: predictor CUDA options borrowed a destroyed
temporary `gpt_params` string. Residency draft configuration now owns that text
across speculative stage copies. Smaller checkpoint candidates and the new
lifetime regression passed after rebuilding: both target and predictor log the
same valid `offload-batch-size=16` option, and option ownership survives local
configuration destruction and stage copies.

| Further candidate | Warm decode, turns 2 / 3 | Pooled warm decode | Client throughput, turns 2 / 3 | Peak GPU | Peak RSS / PSS |
| --- | --- | --- | --- | --- | --- |
| Suffix3, MTP3, no MTP probability floor | 30.73 / 30.41 t/s | 30.57 t/s | 22.80 / 22.65 t/s | 5,607 MiB | 23.61 / 23.53 GiB |
| MTP3 alone, `p_min=0.75` | 39.00 / 37.65 t/s | 38.32 t/s | 27.85 / 26.32 t/s | 5,553 MiB | 23.58 / 23.49 GiB |

Both use the same auto/layout/t6/tb6/ub512/wgt16 baseline and 65,536 context.
Suffix3/MTP3 uses a four-token speculative checkpoint of 191.25 MiB, plus
2.81 MiB convolution shadows; the roughly 63 MiB prompt checkpoint entries
are separate serialized host state. The forced-window candidate's warm draft
acceptance fell to 46.8% / 40.7%, versus 82.1% / 81.5% with the confidence
floor. Neither closes the warm decode gap.

PolyStrata's `src/poly/guesses.hpp` and `src/poly/main.cpp` do not always draft
three tokens. They stop by cumulative draft probability and measured marginal
window/draft cost, and compare lookup against MTP by expected throughput.
Simply requesting three drafts is not equivalent to that policy. ik_llama's
existing MTP `--spec-autotune` can propose window lengths, but explicit stage
`n_max` currently overwrites its proposal during runtime parameter resolution;
no adaptive-window benefit is claimed for these measured candidates.

With the same MTP1 configuration and `-t 8 -tb 8`, warm decode reached
40.49 / 39.02 t/s (pooled 39.74), and client throughput reached
29.41 / 28.43 t/s (pooled 28.91). The complete-expert cache held 931 slots /
1,697 MiB; counters recorded 150,883 GPU expert references and 118,877 CPU
references, with 55.13 GB of weight uploads across the three turns. Sampled
peak GPU usage was 5,414 MiB. This remains below the same-file PolyStrata
repeat's pooled 42.27 t/s decode, despite better client throughput.

The CUDA batch threshold above controls ordinary offloading of host expert
weights. Eligible residency decode windows of 1–16 tokens use the separate
complete-FFN scheduler path, which explicitly dispatches resident experts to
CUDA. A small `-ub` therefore does not by itself disable that decode path.
Both the target and embedded predictor in this run logged and applied
`offload-batch-size=16`; the compiled default is 32.

A separate userspace CPU-cycle profile of the t8/tb8 candidate collected
4,478 samples over roughly 14 seconds of warm turns. Approximately 59.2%
were in libggml, 31.4% in libgomp and 6.7% in libcuda. The libgomp sample
addresses map to barrier spin loops; they do not establish how much elapsed
time could be saved by changing barriers. Q4_K / Q5_K expert kernels accounted
for 32.8% combined exclusive samples, while the sampler was below 1% inclusive.
Profiling throughput is excluded from the benchmark table. Raw data and bounded
symbol summaries are in `fork-auto-ub512-wgt16-mtp1-t8tb8-perf/` under the
artifact directory above.

The one-variable adaptive-cache repeat retained the t8/tb8 MTP1 settings but
used `GGML_MOE_RESIDENT_POLICY=adaptive`. Warm decode was 40.10 / 37.79 t/s
(pooled 38.90), below the clean LRU candidate's 39.74 pooled. It held
942 slots / 1,718 MiB; CPU/GPU references were 112,415 / 153,505 and weight
uploads were 54.0 GB. Sampled peak GPU usage was 5,428 MiB and peak process
RSS/PSS was 23.51 / 23.43 GiB. This workload does not justify switching the
default cache replacement policy to adaptive. The separately profiled LRU
rerun is excluded when comparing benchmark throughput.

Changing only decode threads to 16 (`-t 16 -tb 8`) reached 37.50 / 38.69 t/s
(pooled 38.09), with client throughput 27.79 / 27.75 t/s. GPU peak was
5,505 MiB; process RSS/PSS peaked at 23.51 / 23.42 GiB. More GPU expert
references (161,234 versus 150,883) did not produce better decode: weight
uploads increased to 65.05 GB. Keep t8 as the best measured candidate.

## Session close: best measured flags and unfinished acceptance

The user requested rounding up before the session limit. No additional
experiments or production edits are planned in this session. Against the
existing Qwen launch, the best measured candidate changes these options:

```sh
-t 8 -tb 8 -b 3072 -ub 512 -wgt 16 \
-cuda offload-batch-size=16 --no-mmap \
--moe-resident auto --moe-resident-grouping layout \
--spec-type mtp:n_max=1,p_min=0.0
```

Retain the existing model, 65,536 context, CPU MoE, GPU layer placement,
quantized KV, Hadamard, flash-attention and sampling options. This candidate
was measured with an automatic cache of approximately 1.7 GiB; a numeric
cap remains an upper bound but its speed is not established by this result.
The user's original captured launch was restored as PID3429346 on port8080,
without changing its flags to this candidate. Luna verified ready /health;
root independently checked /proc argv and cwd against the capture. It runs
the rebuilt executable (SHA256 starts7c4ee007), with core dumps disabled.
Benchmark servers and samplers are stopped. The temporary environment capture
was deleted after restoration because it contained unrelated API secrets.

Build, focused cache/CUDA checks and actual-model MTP numerical checks passed.
`git diff --check` passed at session close. Warm decode parity with PolyStrata
is **not achieved** by the measurements: best clean ik_llama pooled39.74,
same-file PolyStrata pooled42.27 t/s. Initial PolyStrata pooled39.95 also
shows comparison variance. Additional paired repeats, an actual near-65k
prompt, and a runtime regression check with residency disabled remain undone.
Configured context65536 and successful16k conversations do not prove the
near-capacity check.

## Follow-up: user-reported 27.7 t/s, 15k reproduction

Luna tested the existing server binary (SHA256
`7c4ee007f32234d3d0b6b307286213f52548d260b2a1dc4a3c57eb2ece6a48ff`)
without rebuilding, using the user's posted flags: t8/tb8, b3072/ub512,
wgt16, CUDA threshold16, no-mmap, residency1697/layout, MTP1/p_min0,
q4 K/V with first/last four-layer Q8 V overrides, context65536. Hadamard
was omitted as in that command. Requests explicitly used temp0.6, top-k24,
top-p0.95, min-p0 and seed42; the application's actual sampling is unknown.
The initial server-reported prompt contained15,075 tokens; each answer
generated256 tokens.

| Request | Total prompt / cached | Prompt processing | Server decode | Client generated tokens / elapsed second | MTP accepted / drafted |
| --- | --- | --- | --- | --- | --- |
| Initial | 15075 / 0 | 57.67s | 37.49t/s | 3.96t/s | 121 / 134 |
| First follow-up | 15408 / 15070 | 2.73s | 37.41t/s | 26.42t/s | 118 / 136 |
| Corrected second follow-up | 15761 / 15070 | 3.51s | 36.24t/s | Excluded from client comparison | 118 / 137 |

Root review caught a harness bug: its original third request omitted the
first assistant answer and first follow-up. That request is excluded. Luna
then sent the complete five-message history, preserving reasoning as ordinary
assistant content. However, the intervening invalid request had disturbed the
cached prefix: the corrected third reprocessed691 prompt tokens, versus the
roughly358 expected without that interruption. Its decode is reported with
this caveat, and its client throughput must not be pooled with the clean
first follow-up. The server had already stopped when a cache-restoration
replay was requested; no reload or extra experiment was performed.

The effective complete cache was1694MiB/929slots under the1697MiB cap,
with512MiB reserve. Both target and predictor applied CUDA threshold16.
Peak sampled GPU use was5356MiB; MTP acceptance on the clean follow-up was
86.8%. Thus this controlled workload did not reproduce27.7t/s in server
decode. Its clean follow-up client rate26.42t/s demonstrates why the display
metric must be identified before claiming the user's slowdown is reproduced.
It does not prove that the user's27.7 figure includes prompt processing.
No Hadamard-versus-no-Hadamard causal comparison was performed.

Artifacts are saved durably in
`.skills/benchmarks/2026-10-12-15k-repro/`, including launch and library
identity, actual requests/responses, server log, timing summaries, and
GPU/process samples. Earlier `/tmp/poly-vs-ik-20261012/` artifacts were no
longer available at this follow-up; their previously recorded results above
are historical. The isolated benchmark server and sampler were stopped.

## Actual user prompt: decode regression reproduced

The user clarified that PolyStrata reaches approximately 40 t/s with the same
requests. Changing request sampling is not the acceptance target. The earlier
synthetic 15k run is not representative of this actual workload.

The persistent server used the posted 1697 MiB/layout/MTP1 launch with 65536
configured context. Its real user requests reported:

| Task | Prompt work | Generated | Server decode | Accepted / drafted |
| --- | --- | --- | --- | --- |
| 18 | 15371 tokens | 602 | 30.37 t/s | 245 / 357 |
| 384 | 5 tokens | 135 | 22.84 t/s | 36 / 98 |
| 484 | 5 tokens | 360 | 27.98 t/s | 149 / 211 |

The latter two requests spent only 140–143 ms processing their prompt. Their
decode slowdown is not explained by prefill or a client throughput metric.
Luna captured the complete rendered 15371-token prompt from an idle slot,
checked its token count, and replayed it with the slot's sampling settings.
The native `/completion` replay generated 253 tokens at 25.46 t/s, with five
prompt tokens evaluated and 105/147 drafts accepted. This replay used the
native endpoint rather than the original chat endpoint and was profiled;
it is a diagnostic reproduction, not a clean comparative benchmark.

During that replay, 42.72% of sampled user CPU cycles landed in OpenMP
barrier spin loops and 44.20% in libggml, including 25.50% in Q4_K and 12.30%
in Q5_K matrix kernels. GPU utilization averaged 61.5% across eight 1 Hz
samples clearly inside generation. These measurements identify CPU expert
work and synchronization as relevant investigation targets. CPU-cycle
shares are not elapsed-time shares and do not predict a speedup.

The working PolyStrata Qwen engine in `src/poly/engine.cpp` queues its shared
GPU expert after the router-copy event, before the host waits for that event
and computes CPU experts. ik_llama previously joined the complete-FFN CPU
worker before scheduling its independent shared expert. A new residency-gated
patch places the shared graph branch between the expert projections and their
weighted reduction. The scheduler queues a same-backend prefix with no copy
inputs before joining the CPU worker, stops before the first DOWN dependency,
and skips that prefix on the next scheduler iteration. It retains the graph's
allocation order and the capped cache; it adds no second expert cache.
Unsupported and nonresident graphs retained ordinary scheduling. The default,
CUDA overlap, and CUDA layout checks all passed, including mixed CPU/GPU
numerical results and cache-allocation fallback. However, the matched cached
replay did not demonstrate a speedup: 32.78 t/s before versus 31.96 t/s with
the patch, both generating 256 tokens and accepting 105/149 drafts. Their
output hashes differed, and actual cache allocations were 1688 versus
1666 MiB, so this is not a bit-identical causal comparison. The other replay
stopped at 170 tokens with the patch versus 256 before and had higher draft
acceptance; its favorable rate does not establish improvement. The overlap
counter confirmed 48,511 nodes were dispatched through the new path.

The new overlap production and test changes were removed after that result.
The earlier residency work remains intact. The exact experimental diff is
saved in `shared-overlap-experiment.patch` under the artifact directory.

Evidence and private prompt artifacts are under
`.skills/benchmarks/2026-10-12-user-request/`. The public analysis contains no
prompt or response text; full prompt and raw profiling artifacts are private
mode 0600. The user server was stopped temporarily under the existing stop/compare/restart
authorization. Restoration uses its captured launch and preserved original
libraries, rather than deploying the experimental overlap build.


### Same-file PolyStrata comparison and draft-window control

Both engines received the captured 15371-token prompt and were configured for
65536 context. PolyStrata loaded the exact same physical GGUF path used by
ik_llama, with a private copy of the configured expert profile. Numeric
sampling parameters and seed were matched. Its native protocol cannot express
ik_llama's `samplers=[]` sequence or stop strings, so the effective sampling
chains and generated output are not identical. These are cached regenerations
of the captured prompt, not two appended conversation messages. Configuring
65536 context does not prove behavior with a near-65536-token prompt.

| Engine / change | Cached decode 1 | Cached decode 2 | Accepted / offered drafts |
| --- | --- | --- | --- |
| ik_llama, preserved original build and flags | 32.78 t/s | 29.99 t/s | 105/149; 91/163 |
| ik_llama, experimental shared-branch overlap (removed) | 31.96 t/s | 34.29 t/s (170 tokens) | 105/149; 75/94 |
| PolyStrata, configured defaults | 44.57 t/s | 42.52 t/s | 107/151; 105/154 |
| PolyStrata, only `--window 2` changed | 45.07 t/s | 42.92 t/s | 90/126; 83/122 |

All cached outputs except the noted 170-token overlap response contained 256
tokens. PolyStrata reused 15370 prompt tokens; ik_llama evaluated five tokens
on each cached regeneration. Rates in this table exclude prompt processing.
The default PolyStrata expert cache was 1451 MiB/796 slots; the window2 cache
was 1562 MiB/857 slots. ik_llama used 1688 MiB/926 slots before the overlap
experiment. PolyStrata's faster decode therefore was not obtained by allocating
a larger expert cache in these runs, but its elastic KV allocation and total
GPU-memory footprint are separate quantities.

Limiting PolyStrata to one draft token retained its roughly 43–45 t/s warm
decode. Wider speculation alone does not account for the observed gap. The
source differences still requiring elapsed-time attribution include persistent
CPU expert workers, background expert replacement versus hot-path missing-weight
uploads, event-scoped router waits, CUDA graph dispatch, and verification-row
pipelining. Existing CPU-cycle samples identify OpenMP spinning and quantized
expert kernels; they do not establish which difference explains the elapsed
performance gap. No confirmed root-cause speedup is claimed.

The original ik_llama comparison transferred 37.01 GB of expert weights across
its cold plus two cached requests (shutdown aggregate, not a decode-only byte
count). Earlier background-policy experiments reduced transfer volume but
increased CPU work and were slower, so this observation does not justify
switching the default cache policy by itself.


A final preserved-build control changed only `GOMP_SPINCOUNT=0`; inherited
`GOMP_SPINCOUNT` and `OMP_WAIT_POLICY` were both unset. Cached decode measured
29.31 t/s (206 tokens, 85/120 accepted) and 27.29 t/s (256 tokens, 86/169
accepted). This noisy, output-divergent control did not demonstrate a gain.
Disabling OpenMP spinning is not an established fix, and the CPU-cycle share
in barrier loops must not be interpreted as recoverable elapsed time.


After removing the shared-overlap experiment, Luna rebuilt `llama-server`
and `test-moe-resident`. Both the default residency suite and `--cuda-layout`
passed with zero failures. Build and test logs use the `backout` names in the
same artifact directory. This proves the focused numerical/cache checks,
not decode parity with PolyStrata.

The original server was restored as PID 179575 on port8080. Its health check
reported one idle slot and zero processing; mapped paths confirmed the
preserved baseline executable and original project libraries. Exact restored
arguments and library paths are in `restored-server-launch.json`.


### Subsequent opt-in implementation, source only

The user requested independently switchable CPU workers, background cache
replacement, event waits, GPU dispatch and pipelining, explicitly without
testing. New CLI/context/scheduler controls are documented in
[moe-resident-options.md](moe-resident-options.md). The previously removed
shared-branch overlap is now available only behind the pipeline option.
Persistent native CPU workers, event-fenced router copies, a persistent GPU
dispatcher and scoped resident verification CUDA graph eligibility were added;
the existing background policy is now explicitly selectable from the CLI.
All experiments default off, and master residency disable clears their effective
configuration. The pipeline currently covers independent shared-expert work
within a layer; the two-half cross-layer verification scheduler is not added.

No build, tests, inference, comparisons or server restart were performed for
this subsequent implementation. Earlier measured results do not establish the
correctness or speed of these new combinations. The public context-parameter
struct has appended fields, so dependent applications/libraries need rebuilding.
