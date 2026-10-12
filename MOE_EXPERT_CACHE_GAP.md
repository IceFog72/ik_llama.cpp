# MoE expert cache: strata-poly against ik_llama (IceFog72 fork, `ft-slice-a-profiler`)

Compares how the two engines keep routed experts on the card for Qwen3.6-35B-A3B (and the other MoE models
strata-poly runs), and lists what the fork lacks.

Everything marked **[measured]** came from a run on a machine named beside it. Everything marked **[code]** is a
reading of the two checkouts, not a benchmark. Nothing here is a benchmark of the fork: llama-bench rejected
`--moe-resident` and `-c`, and llama-cli in this tree has no `-no-cnv`, so no fork number was ever produced (see
*Comparing fairly*).

Lineages involved: upstream llama.cpp, ikawrakow's ik_llama.cpp (the fork), Unsloth's fork at `86ebfef` (what
PolyStrata's docs benchmark against), and the llama.cpp fork PolyStrata vendors at `third_party/llama.cpp`, whose
ggml/gguf-py PolyStrata's setup reports at `3cf0325`.

## 1. Three regimes, and which engine wins each

| Regime | Measured | Engine |
| --- | ---: | --- |
| Whole model on one card (24 GB+) | **180 tok/s** Qwen3.6 and Ornith, 165 Gemma 4; prompts 6,000-9,000 tok/s **[measured]** (PolyStrata `docs/BACKENDS.md:387`, against Unsloth's fork at `86ebfef`) | llama.cpp |
| Model does not fit, ~8 GB given to it | **134, 164-166** tok/s with guesses; 92 after ~7,700 tokens; reads 2,250-2,300 tok/s **[measured]** (PolyStrata `docs/BACKENDS.md:400`, RTX 3090-class, 24.4 GB kept free via `--vram-reserve-mib 24400`) | strata-poly |
| 6 GB RTX 2060, 39 GB RAM | **5.2 tok/s** on strata-poly's first start **[measured here]** | strata-poly |

Two things follow, and the repo says the first itself: *"It cannot do that on a card the model does not fit, which
is the case this engine is for"* (`docs/BACKENDS.md:387`). So the 180-vs-134 comparison only says that when the
model fits, a plain llama.cpp run wins. The fork's resident-pool slices (B1-B4) are an attempt to have llama.cpp
work in the middle regime, which is exactly where strata-poly was built to live.

The 6 GB number is not a mechanism failure. Setup's own line for that card: *"about **1 of its 20 GB of experts**
fit this card"*. One GB of resident experts against a 20 GB pool, against 45-60% at 8 GB and the whole pool when
the model fits. That ratio, not the cache policy, sets the number.

## 2. The warm-up: why strata-poly gets faster after two or three answers

This is the part that has no equivalent in the fork. strata-poly writes what an answer actually used to disk and
reads it back on the next start.

- `--expert-profile FILE`: "expert use counts, read at the start and written back after an answer, every 10
  seconds at most, and at the end" (`docs/GLM.md:236`; written from `src/poly/main.cpp:672,928`, read at
  `src/poly/engine.cpp:1061`).
- Placement is by *use per byte*, mixing the profile's counts with this run's (`src/poly/engine.cpp:685`,
  `fill_expert_cache()`), so the slots that buy the most use per byte go first.
- During an answer the cache follows the routing: *"the share went to 50% and the speed from 26.4 to 30.7
  tokens/s"* for a 400-token answer with code in it **[measured]** (`docs/GLM.md:167`).
- Without a profile it has nothing to learn from and "keeps the same number of experts from every layer, so the
  second start is the one to measure" (`docs/GLM.md:107`).

So the observed shape on a small card is: cold start, then each answer leaves the resident set closer to what
that user actually routes to, and two or three answers in, strata-poly is working from a profile tuned to the
workload. The fork's counters are in-process only (section 3, row 2), so its resident set is born cold every
process.

## 3. Where a token's time goes

| # | Mechanism | strata-poly | this fork |
| --- | --- | --- | --- |
| 1 | How the resident set is chosen | Preplanned at start: use per byte, profile first, then this run's counts (`engine.cpp:685`, `engine.cpp:1061`) | Equal fraction of the budget per layout, `n_expert_used * 2` slots per layer (`k_working_sets = 2`, `ggml/src/ggml-backend.cpp:3072-3073`) |
| 2 | Persistence | Written to a file after each answer | None. `moe_resident_route_use_counts` is calloc'd with the sched and freed with it (`ggml-backend.cpp:3190`, `:3186`); it saturates at 2 - *"Token frequency within one batch is not evidence of temporal reuse. Admission only needs two distinct visits; saturating at two is enough"* (`ggml-backend.cpp:3247-3250`) - and admission needs `>= 2` (`ggml-backend.cpp:3267`) |
| 3 | Cost of a resident hit | Zero-copy and fused: `moe_rows()` sorts the cached experts by slot address and merges adjacent ones into **one launch per tile class** (`engine.cpp:1662-1680`); slot geometry is set so a layer's slots are consecutive launch matrices (`engine.cpp:708-712`) | One `ggml_backend_tensor_copy_async` per expert, slot into the graph's working tensor, on **every** hit (`ggml-backend.cpp:3482`) |
| 4 | Cost of a miss | Computed on the CPU while the card does its share (`engine.cpp:1402-1408` → `cpu_experts()`, `engine.cpp:1481`); no weights cross the bus | H2D upload of the expert plus the slot fill, both async, and a sync when there is more than one copy stream (`ggml-backend.cpp:3504-3540`) |
| 5 | Dropping work | Experts the router ranks at `--tail-skip` or later are not computed at all (`engine.cpp:1414-1425`; 6 for qwen36) | Nothing equivalent |
| 6 | Eviction | A swap in only when the incoming expert is used at least **twice** as much as the one it replaces: `if (in.recent < 2.f * out.recent + kSwapMin) continue;` (`engine.cpp:948`) | LRU by `last_used` clock (`ggml-backend.cpp:3502`); admission needs reuse evidence, else the request stays on the H2D path (`bypasses++`) |
| 7 | During a prompt | The cache does not move: *"moving the cache while the prompt was read cost 3% of the reading speed (measured)"* (`engine.cpp:877`); all a prompt's experts run on the card through a staging buffer with llama.cpp's batched kernels (`docs/BACKENDS.md:123`) | `MOE_FFN_R_ACT_BATCH` rejects the complete-FFN path for prefill; `--prefetch-experts` streams the next MoE layer ahead (`ggml-backend.cpp:4321-4340`) |
| 8 | Where the file's pages are | Threads are kept on the NUMA node that holds the experts' pages: from the other node the same work took 30% longer, an expert 99 us against 59, a token's experts 16.4 ms against 10.5 **[measured]** (`docs/BACKENDS.md:374-382`) | Nothing equivalent (moot on a 1-node box; this one is 1 node, 16 CPUs, 40 GB) |
| 9 | On by default | Yes, always on, profile optional | **No.** `moe_resident = 0` (`common/common.h:479`), `moe_resident_grouping = false` = shared slots (`:482`), `moe_resident_zero_fill = false` = old profiler (`:481`) |

Also in strata-poly, and worth knowing when comparing: `--expert-swaps 16` uploads in flight per answer,
`--window 4`/`--lookup 3` speculative decode, CUDA graphs for a token's fixed launches
(`docs/GLM.md:234-240`), and a per-call check that the resident slot is still valid (`engine.cpp:1985`).

## 4. What the fork already has

- Resident pools per bank role with real geometry, auto sizing against a VRAM budget
  (`ggml/src/ggml-backend.cpp:3040-3110`, `ggml/src/ggml-cuda/moe-resident.h`).
- Route-use counters with reuse-gated admission and a graceful bypass to the baseline H2D path
  (`ggml-backend.cpp:3504-3511`) - the same idea as strata-poly's hysteresis, weaker evidence.
- The complete-FFN fast path and per-reason reject counters
  (`ggml_backend_sched_moe_ffn_scan`, `ggml-backend.cpp:1543-1574`, reported at `:4463-4497`).
- Async prefetch of the next MoE layer's weights (`moe_prefetch`, `ggml-backend.cpp:4313-4340`).
- `--moe-resident auto` that "shares complete experts across layers and splits fused single-GPU decode between
  CPU/CUDA" (`common/common.cpp:3384`).

The mechanism exists. What is missing is that it is off, it copies on every hit, it forgets everything between
processes, and on the canonical launch it only catches a fifth of the MoE nodes.

## 5. What the fork lacks, ranked by expected gain

1. **Make the fast path common, not 21%.** The fork's own profiling on its canonical launch reports
   `candidate-nodes=1560 qualified-layers=40 qualified-events=325` (commit `b2ce67cc`) - about a fifth of the
   MoE nodes reach the complete-FFN path. Every node that misses pays row 3 or row 4 per expert. Read the reject
   counters first: `BANK_NOT_HOST` (weights not in host memory), `ACT_BATCH` (prefill), `UNSUPPORTED`, `REPEATED`,
   `SCRATCH`. This is the whole gap in one number.
2. **Make a hit free.** Point the MoE matmul at the resident slot instead of copying the expert into the graph's
   weight tensor. One D2D copy per expert per token, at a few MB of experts a token on a 35B-A3B, is the single
   largest per-hit cost in the resident path.
3. **Choose the resident set by use per byte, and keep it between runs.** LRU churns when two experts alternate,
   and a process that forgets starts cold every time. The counter saturating at two says an expert was *seen
   twice*, nothing about how often - the fork's own comment at `ggml-backend.cpp:3247` states the tradeoff
   ("Token frequency within one batch is not evidence of temporal reuse. Admission only needs two distinct
   visits; saturating at two is enough"). At 6 GB that is enough signal to admit an expert but not enough to
   choose *which* expert to keep. strata-poly's file is 101 KB for this model
   (`PolyStrata-data/packs/qwen36-ud-q4_k_m/expert-profile.txt`) and is the difference between its first and
   fourth answer.
4. **Fuse adjacent residents into one launch.** strata-poly's `moe_rows()` gets this from slot geometry, so a
   layer whose experts are all resident is one kernel per tile class rather than one per expert.
5. **Add eviction hysteresis.** `in.recent >= 2 * out.recent` costs nothing and stops LRU thrash on two
   near-equal experts, which is the common case at 6 GB.
6. **Freeze the cache during prefill** and run a prompt's experts through a staging buffer, rather than letting
   routing of a prompt move the resident set (strata-poly measured the move at 3% of read speed).
7. **Keep non-resident experts on the CPU** instead of uploading them, and consider a tail-skip rank. On a card
   with 1 GB of resident experts this is most of the work.
8. **Default it on.** `moe_resident = 0` means none of the above is measurable by a normal launch.

## 6. Comparing fairly on this machine

A default launch is not the fork's best case. What is off by default and changes the run:

| Flag | Default in this tree | What it changes |
| --- | --- | --- |
| `--moe-resident auto` (or `N`) | **0** (`common/common.h:479`) | the resident pool and the complete-FFN path at all; `--moe-resident-mib N` requires `auto` (`common/common.cpp:922`) |
| `--prefetch-experts`, `--prefetch-experts-threads N` | **false** (`common/common.h:487-488`) | streams the mmap'd experts' pages into the file cache before a token needs them (Linux only). The fork's counterpart of a measured effect: Qwen3.6's experts on the CPU took 5.2 to 5.8 ms a token and take 3.8 to 3.9 once the pages are mapped **[measured]** (`docs/BACKENDS.md:437`) |

Worth trying, unmeasured: `--moe-resident-grouping layout` (default `off` = shared slots, `common/common.h:482`) and `--moe-resident-profiler new` (default `old`, positive fills only, `common/common.h:481`).

Already on, so not part of any comparison: fused MoE. `-no-fmoe` / `--no-fused-moe` turns off `fused_moe_up_gate`,
"fused up*unary(gate) op for MoE models" (`common/common.h:448`, default `true`; flag at `common/common.cpp:2163`).
That is an op fusion inside the MoE FFN, not the complete-FFN path and not residency - different thing from what
listing it beside the residency flags implies. Two name traps: `-fmoe, --fused-moe <0|1>` is in llama-bench's own
parameter list only, so `-fmoe 1` is not a llama-server flag at all; and the params dump prints
`fused_moe: ... # default: false` for a default that is `true` (`common/common.cpp:5743`), a comment bug.

Two arg problems found while trying:

- `llama-bench` rejects `--moe-resident` and `-c` (its own usage list only). Use `llama-server`, which takes the
  common parameters the run config already uses.
- `llama-cli` in this tree has no `-no-cnv`.

Fair means: same GGUF (`/mnt/Kingstone_SSD/GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, sha256
`0b21525e...dac58b`, 22,663,387,424 bytes), same card, same free RAM, and strata-poly on its **third or later**
answer so both sides are warm. Against that, the fork's own shutdown counters are the numbers to read:
`moe-resident complete-ffn slots=... cache=... MiB ... lookups= hits= misses= admissions= evictions=
bypasses= h2d=` (`ggml-backend.cpp:4455`) and the per-layer list of layers without complete-FFN coverage
(`:4495`).

## 7. Not measured, and one number to distrust

- No fork token rate exists. Everything above about the fork is a reading of its code.
- strata-poly's 5.2 tok/s here was a first start with 9-11 GB of free RAM; the profile it wrote (101 KB) was
  created by that run, so a measured comparison needs a run with that profile already present, and ideally
  several answers in.
- PolyStrata's own docs warn that the ggml checkout moves the numbers: "Setup's build of the engine wrote 38 to
  43 tokens/s where the development build wrote 41 to 44 ... the two take ggml from different checkouts, and the
  difference was not looked into" (`docs/BACKENDS.md:371`). Compare builds on the same ggml commit or the gap
  you measure is the checkout's.
