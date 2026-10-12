# Optional resident expert execution

These switches select experimental execution paths for the single-CUDA,
complete-expert residency scheduler. They are startup settings and take effect
in eligible fused expert decode/verification windows of 1–16 tokens. Rebuild
`llama-server` and its libraries before using them.

| Setting | Values | Behavior |
| --- | --- | --- |
| `--moe-resident-cpu-workers` | `on`, `off` | Keep a native CPU graph worker team with bounded spinning and condition-variable waits. Expert math and graph barriers remain in the existing CPU executor; explicit affinity and NUMA retain the ordinary backend executor. |
| `--moe-resident-cache-policy` | `lru`, `adaptive`, `background` | Select immediate LRU admission, immediate frequency-aware admission, or existing-GPU-hits plus CPU misses with asynchronous cache promotion. Explicit values override `GGML_MOE_RESIDENT_POLICY`. |
| `--moe-resident-profile` | file path | Load Strata-compatible counts, globally rank experts by use per padded byte, and preload the selected experts before the first resident decode. With adaptive/background replacement, accumulated counts guide victim and candidate selection. |
| `--moe-resident-profile-save` | file path | Save prior plus observed routing counts on clean scheduler shutdown. No output file is written unless this option is set. |
| `--moe-resident-events` | `on`, `off` | Fence router/activation D2H with a CUDA event instead of synchronizing the entire compute backend. With pipelining, queue an alias-safe independent shared branch behind the event before waiting. |
| `--moe-resident-gpu-dispatch` | `on`, `off` | Keep a GPU dispatch thread. It submits expert uploads, resident kernels and any deferred shared branch while the caller computes CPU experts. Join dispatch before merging CPU results or advancing the graph. |
| `--moe-resident-cuda-graphs` | `on`, `off` | Extend resident complete-FFN CUDA graph eligibility to verification windows up to 16 tokens, with a stable graph identity per layer/window width. `off` retains the existing CUDA graph policy. |
| `--moe-resident-pipeline` | `on`, `off` | Place the independent shared-expert branch ahead of routed reduction and submit it while routed CPU experts execute. Stop at the first routed-output dependency; skip already submitted nodes on the next scheduler split. |
| `--moe-resident-verification` | `on`, `off` | Extend complete-FFN residency to 2–16-token verification windows. When off, only single-token decode uses that executor; larger windows keep ordinary expert scheduling. |
| `--moe-resident-mtp` | `on`, `off` | For Qwen3.5 MoE only, select logits before the vocabulary projection, retain all hidden rows, use reduced predictor warmup graphs, cap predictor microbatching at 32, and include predictor expert banks in full CPU-MoE placement. When off, preserve ordinary MTP graphs, memory reservations, microbatching and predictor placement. |

All on/off switches default to `off`. With no explicit cache policy, the
existing environment selection remains in effect (`lru` when unset). Select
`--moe-resident-cache-policy lru` to disable background/adaptive replacement
explicitly. Repeated switches use the last value.

The master setting remains `--moe-resident [N|auto]`: N is an expert-cache
cap in MiB, and a bare flag or `auto` selects the automatic budget. Keeping the
individual options in the command and setting `--moe-resident 0` disables all
of their execution paths. Internal legacy fixed-slot callers cannot enable
these options; the complete-FFN experiments require auto residency.

To explicitly select every experimental path, append this to the
existing model, context, CUDA, sampling and cache-type settings:

```sh
--moe-resident 1697 --moe-resident-grouping layout \
--moe-resident-cpu-workers on \
--moe-resident-cache-policy background \
--moe-resident-events on \
--moe-resident-gpu-dispatch on \
--moe-resident-cuda-graphs on \
--moe-resident-pipeline on \
--moe-resident-verification on \
--moe-resident-mtp on
```

The example cap is a user choice, not a required value. Change any `on` to
`off` independently; choose `lru` to turn off background replacement. Existing
`-ub 512 -cuda offload-batch-size=16`, context and MTP settings remain applicable.
The embedded MTP predictor does not create another resident cache or worker
team. With MTP shortcuts off it keeps ordinary expert placement. Enabling the
shortcuts with full CPU-MoE placement also places predictor expert banks on CPU.

The expert cache retains the existing aggregate cap and free-memory reserve.
Background replacement uses a bounded pinned host staging buffer and a separate
upload backend; it promotes into existing slots. CPU worker stacks/scratch and
CUDA graph resources are additional process/runtime memory, not expert-cache
weights. No second expert cache is introduced by these options.

The pipeline here overlaps the independent shared expert within a layer. It
is not PolyStrata's two-half cross-layer verification pipeline, which also
requires row-specific recurrent state and attention dependencies. It falls
back to later submission if early execution would alias routed projection
storage. Unsupported graphs use the ordinary scheduler path.

Startup logs show requested experiments. Complete-FFN shutdown counters include
`cpu_worker_jobs`, `gpu_dispatches`, `router_waits`, `overlap_nodes`,
`early_overlap_nodes`, and `cuda_graph_calls`, alongside existing promotion and
transfer counters. A CUDA graph call records use of the scoped entry point;
architecture/build/environment guards can still select direct kernels, so that
counter is not a count of graph replays. `GGML_CUDA_DISABLE_GRAPHS` and CUDA
backend graph settings remain authoritative.

This implementation was reviewed as source only. No build, test, benchmark or
server restart was performed for these switches, at the user's request. The
previous overlap experiment's validation does not validate the new event,
worker, dispatcher or graph combinations. No speedup or PolyStrata parity is
claimed.


## Profile planning and reuse

The source implementation follows the local PolyStrata engine's startup plan:
rank every eligible layer/expert by `(prior + observed uses) / padded expert
bytes`, greedily select fitting experts across layouts, then preload in
layout/layer/expert order. The shared allocation stays within the configured
MiB cap and the existing free-memory reserve. A layout may receive zero slots;
its missing experts still run on CPU. No expert is dropped from computation.
GPU hits reuse their weights across tokens and requests.

The input is plain text with three integers per row:

```text
# layer expert count
0 0 1563
0 1 42
```

Indices start at zero. Blank lines and `#` comments are accepted. A duplicate
row replaces the preceding count. Invalid rows, negative counts, missing files
and profiles with no positive counts fail initialization with a
line/path diagnostic. All model layers are retained in the imported and saved
counts, including the embedded MTP layer. Out-of-range indices are rejected.
For this Qwen model the metadata reports 41 layers: target layers 0–39 and MTP
layer 40. The format does not identify the GGUF; use counts from the same model
and expert ordering. Dimension checks do not prove model identity.

With `background`, existing hits run on GPU and misses run on CPU. After a
window completes, an eligible miss can replace a weaker unprotected slot on
the background upload backend. With a loaded profile, both candidates and
victims use accumulated prior plus observed counts; equal counts do not cause
replacement. Slots within a layout have equal byte cost, so this comparison
preserves use-per-byte ordering within that layout. Global allocation across
layouts happens when the cache is allocated; online replacements retain that
allocation. The existing per-layer recent-use policy remains when no profile
is loaded. LRU may be selected explicitly and retains immediate miss uploads.

Observed counts include routed expert work in eligible decode/verification
windows, including warmup and speculative rows. They do not count large
prefill batches or only accepted output tokens. Saving adds observed counts
to the loaded prior, saturates at the signed 64-bit maximum, and uses a
same-directory temporary file followed by rename. Saving happens on clean
scheduler shutdown, not after each response. Forced termination can lose the
current run's observations. Imported MTP counts are preserved, but the target
planner selects only layers present in its own graph. The embedded MTP
scheduler neither preloads nor saves a second expert cache; its routing is not
added to these observations. Sharing one resident cache with MTP remains an
implementation gap relative to Strata.

The launcher preset `qwen36-moe-12-profile` retains the 65,536-token context,
`-ub 512 -cuda offload-batch-size=16`, MTP and existing KV formats. It uses
background replacement with CPU workers, event waits, GPU dispatcher, extended
CUDA graphs and shared-branch pipelining all off, to isolate the profile/cache
change. Its local profile starts as a copy of the actual Strata profile:

```sh
--moe-resident 1697 --moe-resident-grouping layout \
--moe-resident-profile /mnt/LLM/Text/llama-launcher/qwen36-ik-expert-profile.txt \
--moe-resident-profile-save /mnt/LLM/Text/llama-launcher/qwen36-ik-expert-profile.txt \
--moe-resident-cache-policy background
```

The original Strata profile is untouched. The explicit save flag updates only
the launcher copy so a later restart can reuse ik_llama observations. Remove
both profile flags to disable profile planning/learning; `--moe-resident 0`
disables all residency paths and ignores both file paths. The 1697 MiB cap is
inherited from the user's current launcher settings and remains adjustable.

Successful initialization/use prints:

```text
ggml_backend_sched: resident profile loaded: ... positive rows ...
ggml_backend_sched: resident profile preloaded=... experts allocated=... MiB cap-budget=... MiB
```

## CPU row-task withdrawal

The user reported that preset `01-cpu-workers` completed immediately with zero
output and an implausible throughput display after the direct CPU row-task
change. This is an empty-response regression; a crash has not been established.
The direct row-task implementation and atomic mailboxes were withdrawn from
the source. `--moe-resident-cpu-workers on` again uses the preceding native
CPU graph worker pool. The new profile preset leaves that optional pool off.

No build, test, benchmark, inference request or server restart was performed
for this update. The rollback has not yet been shown to resolve the empty
response, and profile planning has not yet been shown to improve throughput.
Rebuild the server and its libraries before using the new preset.

## Output regression containment

The user reported coherent text degenerating into gibberish with bare numeric
residency, MTP, Q4 K/V, Q8 boundary V layers and K/V Hadamard enabled, while
the five execution switches were absent. Source inspection found that the
earlier selected-logit MTP graph and multi-token resident executor still
activated through the master residency setting alone.

Both are now explicit options, off by default. Omitted switches therefore
keep ordinary MTP and multi-token expert execution while retaining the
single-token resident cache. Master residency off disables both options.
The ordinary MTP path uses larger output/workspace reservations and may leave
less VRAM for expert weights; the requested MiB value remains an upper bound.
There is no change to context size, KV types or Hadamard arithmetic.

The selected-logit graph also lacked an output-lifetime declaration for the
full hidden-state tensor. After GET_ROWS, the allocator could recycle that
storage for the vocabulary projection before the post-graph hidden readback.
That tensor is now marked as an output when this optional graph is selected.
This is a source-level defect; it has not been established as the sole cause
of the reported generated text. In particular, a bad draft proposal alone
should still be rejected by target verification. Multi-token dispatch is
isolated separately rather than asserted to be the cause.

No build, test, inference request or server restart was performed for this
change. Existing optional numerical fixtures now select the explicit options
they exercise; they were not run. A rebuild of the server and libraries is
required. The user's reported command requires no new flags: both options
remain off when omitted. Startup diagnostics include `verification=0 mtp=0`.
