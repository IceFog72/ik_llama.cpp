# Adaptive microbatch workspace: implementation plan

Status: plan only. Baseline: ft-slice-a-profiler, a59f30e2. No source changes, build, test, request or server restart for this plan.

## Intended behavior

Process a large uncached prompt with the configured maximum microbatch (example 2048). After prompt processing and embedded predictor warmup, release the large temporary compute allocations, reserve the generation working set (example ceiling 512), and give eligible reclaimed VRAM to resident experts. On a later large uncached prompt, reclaim expert space before growing the compute workspace again. Short additions that fit the generation ceiling stay small. Keep 65536 context, KV types, Hadamard settings, model weights, recurrent state, sampler state and accepted/speculative token semantics unchanged.

Terminology: llama_decode is the API used by both prompt processing (prefill) and token generation. Transitions must use the request phase, not the function name. A generation ceiling of 512 does not process or reserve 512 actual new tokens on each step; actual generation and verification graphs may contain only a few token rows.

## Observed code

- src/llama.cpp:9902 builds a startup worst-case graph from min(n_ctx,n_ubatch), and :9951 reserves it.
- ggml/src/ggml-alloc.c:762-780 only reallocates physical compute buffers when new_size exceeds cur_size. A smaller graph keeps the previous allocation.
- ggml/src/ggml-backend.cpp:4590 reset clears assignments and allocation state, not the physical compute buffers.
- ggml/src/ggml-cuda.cu:335 legacy temporary pool caches returned allocations; :433 VMM pool grows physical mappings while free() only reduces pool_used. Both can retain prefill memory beyond the graph arena.
- ggml/src/ggml-backend.cpp:4601 reserve synchronizes and clears the complete-expert cache before reservation. Blindly using it at every phase transition would lose resident hits.
- ggml/src/ggml-moe-resident-ffn.inc:203 returns an existing cache immediately; cache creation :218 measures actual free memory. Existing caches do not expand simply because other memory was freed.
- src/llama.cpp:653 reset_scheduler invalidates both target and MTP reusable graphs.
- src/llama.cpp:8495 also reserves graphs after KV maintenance. That path must use the active workspace ceiling or it would accidentally restore the large allocation during generation.
- examples/server/server-context.cpp:4403 marks the slot processing before the final prompt batch is actually executed. This marker alone is too early to release storage.

## Configuration and ownership

Proposed new option: --moe-resident-ubatch 512. Default 0 disables adaptation. -ub 2048 remains the configured maximum. Enabling adaptation requires automatic expert residency, causal inference and initially np=1 on one CUDA GPU. Unsupported configurations get a clear validation error when the new option is requested; omitted option preserves baseline behavior.

The user subsequently explicitly requested the CLI merge as a separate change on this restored branch. The common parser now accepts --moe-resident [N|auto], where N is a MiB cap, bare/auto selects automatic sizing, and 0 disables residency. --moe-resident-mib remains a hidden compatibility alias. Adaptive workspace remains a plan; its implementation must not restore other experimental code from the saved branch.

llama_context owns configured maximum, generation ceiling, active workspace ceiling and phase. Keep cparams.n_ubatch / llama_n_ubatch as configured limits; use a separate active value for execution chunking and all workspace reservations. Server owns request phase, llama_context owns safe transitions, scheduler owns compute allocations and resident slot state, CUDA backend owns temporary pools/captured graphs. One memory coordinator budgets target expert growth after accounting for the predictor's workspace. No second large workspace is kept in parallel.

## Transition protocol

1. Before a genuinely large uncached prefill, finish previous work/readback, release enough expert-cache storage, invalidate reusable/captured graphs referencing movable allocations, and reserve the large workspace. Chunk the prompt at the active ceiling. Cached prefixes are not recomputed.
2. Complete the final target prefill batch and predictor warmup. Consume/copy logits and MTP hidden outputs into their ordinary owned host buffers before discarding graph storage. Perform the transition before the next generation compute, not merely when slot.state changes.
3. Synchronize affected target/predictor backends and resident I/O. Drop graph/split/view descriptors referencing the old compute arena. Release the old physical compute buffers; reserve/rebind fresh buffers for the small ceiling at the full configured context and supported verification width. Host graph metadata can retain its maximum capacity because extra RAM is acceptable.
4. Invalidate CUDA graph captures using old temporary addresses, then trim unused CUDA pool allocations. Legacy pool: free cached idle buffers only. VMM pool: release idle physical mappings safely, respecting recorded mapping extents/granularity. Retaining virtual address space alone does not retain physical VRAM. Do not trim while allocations or graph captures can still use them. Leave model/KV buffers and library handles intact.
5. Reserve/prewarm the small target and predictor working sets before spending reclaimed memory on experts. Measure free device memory and recompute the aggregate expert budget after those reservations and a bounded headroom guard. Respect any explicit expert cap. Expanding expert allocation is a separate operation from shrinking workspace.
6. Rebind the expert-cache geometry and invalidate any dependent resident CUDA captures. Resume generation. Do not repeat trimming or resizing for every token. A short follow-up prefill <= small ceiling uses the small workspace and retains its resident cache.

## Expert reuse and resize strategy

The baseline has a monolithic complete-expert buffer and bank offsets derived from capacity. Resizing that allocation changes addresses/offsets; pretending a vector resize preserves valid GPU slot references is incorrect. For the first implementation keep that layout and existing numerical kernels.

Before any necessary cache rebuild, retain (layer,expert), bank identity and LRU priority in host metadata. Plan the new capacity and select surviving experts using that existing priority. Free the old allocation before allocating the replacement to avoid requiring old+new VRAM simultaneously. Refill surviving identities from original host expert banks in preferred order, optionally lazily in bounded chunks when a large refill would delay first-token delivery. Unfilled slots must remain misses until uploads complete. No full model copy and no second permanent RAM weight cache are needed.

This preserves the remembered resident set/priorities, but cannot promise that all expert bytes remain on GPU across reallocation. Reload cost must be included in response latency. Incremental stable-address growth or independently allocated cache regions is a later optimization only if resize/refill cost justifies it; multiple regions need explicit dispatch changes and must not be added to the first correctness patch.

## Memory contract

Generation expert budget <= min(explicit cap if present, physical VRAM remaining after persistent weights + full-context KV/recurrent state + both small compute working sets + CUDA/library reservations + headroom).

Reclaimed bytes are the measured reduction in graph arenas plus idle CUDA temporary storage, not 75% of total VRAM when 2048 becomes 512. Expert slots round down to whole experts. If an explicit cap is already reached, reclaimed memory remains free unless the user changes that cap. Adaptive workspace does not authorize exceeding it.

Large-prefill allocation must occur after reclaiming expert space. Try decreasing prefill ceilings 2048 -> 1024 -> 512 on recoverable allocation failure; keep the fallback for that prefill. Existing CUDA temporary-pool allocators use fatal CUDA_CHECK on allocation errors, so recoverable fallback requires an adaptive-path allocation/status seam plus conservative preflight budgeting; a naked retry around llama_decode cannot recover a process-aborting OOM. Small workspace allocation must succeed before any expert expansion. Failure to expand experts keeps the smaller working cache or CPU fallback rather than breaking generation. Do not advertise whole-transition atomic rollback on arbitrary OOM without implementing it.

## Scope and implementation order

1. Add opt-in config and context phase/active-ceiling state; centralize existing startup and KV-maintenance reservation paths around the active ceiling. Add no new attention, FFN, quantization or MTP numerical shortcuts.
2. Add explicit physical graph-workspace release/re-reserve at an idle scheduler boundary; preserve persistent model/KV state and clear every old graph pointer.
3. Add backend-owned safe idle-pool trimming and capture invalidation, covering both pool implementations; prewarm small working sets.
4. Add bounded expert-cache replan and identity/priority preservation, with correct budget accounting on both transitions.
5. Integrate server phase notifications for target and predictor, with short-follow-up hysteresis and recoverable allocation behavior. Do not enable until the memory handoff works in both directions.

Proposed diagnostics: phase, configured/active ubatch, graph bytes before/after, CUDA pool physical bytes before/after, expert bytes/slots before/after, full context size, surviving/refilled expert identities, transition duration and fallback reason. Report transition latency separately from prompt speed and steady generation speed.

## Acceptance evidence when execution is authorized later

No validation is being run now. Future acceptance must use the user's same GGUF/settings, full 65536 configured context, a roughly 15k uncached prompt plus two follow-ups, MTP and K/V Hadamard enabled. Observe both physical-memory transitions, unchanged persistent cache/state shapes, valid finite outputs, expert-cap compliance, short-follow-up cache retention, and bounded behavior near memory exhaustion. Include first-token/whole-response latency, prompt throughput and steady decode throughput. Compare against fixed 512 and fixed 2048; batch arithmetic can differ numerically, so do not demand identical generated prose or claim bitwise KV equality across different kernels.

## Decision assessment

Confident: retaining the large allocation is an allocator/performance policy, not a model requirement; a synchronized phase handoff can reuse those physical bytes for experts without converting conversation KV.
Doubtful: workspace alone may not free enough bytes, explicit expert caps may limit growth, and allocation/capture/refill overhead can consume the speed benefit for short responses. Qwen recurrent checkpoint state and predictor output lifetimes make an unscoped n_ubatch assignment unsafe.
Decision: one opt-in phase-aware handoff with real graph/pool release and explicit expert resize. Keep the ordinary math paths and rolled-back branch intact. Measure benefit before adding a self-tuning controller or new kernels.
