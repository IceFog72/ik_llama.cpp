# Plan 005: Session reuse and bounded background replacement

Baseline: committed 6a989a0c (bounded CPU handoff; prior observed warm 37.44 t/s). The working tree was clean before this task; no empty checkpoint commit is needed. All execution changes remain under automatic residency with profiler=new. No MTP predictor, expert omission, KV change or expert-cache VRAM growth is introduced.

## Policy

Keep independent 128-model-pass and 8-pass histories. Stable residency benefit uses the long frequency over one bounded effective history horizon, 128/ln(2) ≈ 185 model passes, capped by the recent frequency so an eight-pass burst cannot manufacture stable long-term demand. Prefill seeds the recent accumulator at 1/16 the long scale. Actual router IDs update both histories; these histories never substitute for actual routing.

A token-conditioned forecast offers at most one imminent use, discounted by measured forecast accuracy. It can justify a predictive admission independently of the stable horizon; it is not added on top of history demand. Reactive admission restores the strong two-times history and benefit hysteresis, including a conservative transfer-cost margin. Predictive admission pays its cost and the incumbent opportunity cost with a smaller 1.1 value ratio; the same bounded traffic limit applies. New entries receive up to eight model passes of grace while estimated saved CPU time remains below estimated admission cost. This is an estimate of repayment, not a measurement of actual realized critical-path savings. Invalid identities, reclaim and release still bypass policy protection.

Benefit uses estimated marginal exposed CPU join savings, with separate width/cardinality observations and clamped adjacent-cardinality differences after repeated samples. Cold or sparse samples use observed exposed cost per row, bounded by turnaround, as an explicitly approximate fallback. The earlier uncalibrated half-average fallback contributed to lock-in. Negative/noisy differences clamp to zero; there is no positive turnaround-cost floor for hidden CPU work. The per-layer smoothed marginal estimate is approximate across differing route mixes and widths.

Admission cost adds measured successful recurring policy/reservation-map overhead, worker staging/submission time and timed GPU upload duration, with conservative cold estimates and a 25% margin. GPU timing alone starts after host staging and cannot describe that cost. One-time backend/event/buffer/worker setup is charged to the admitted entries and reported separately, then excluded from recurring cost learning. The additive estimate may double-count overlap, and excludes rejected-attempt aggregate cost and publication-map work; it is a conservative scheduling approximation, not an exact end-to-end measurement.

Rank a bounded 64-slot victim shortlist once per approximate model pass with a partial sort. Validate current slot identities, active/forecast/grace protection and current value before mutation. Reuse candidate and predictive-protection scratch; compute candidate values once before choosing at most two. No distribution optimizer or exact prediction of last-miss elimination is introduced.

## Batch shape and ownership

One pending background job owns a vector of at most two complete expert entries and up to six bank-copy descriptors. Total staging is limited to two experts and an 8 MiB padded-size target; a single expert larger than that remains allowed, matching the old ability to upload one expert. All staging is host RAM. Victims are selected before mutation; staging allocation must succeed before reservation. Reserved slots are unavailable on host/device until the batch completion event is ready.

One reservation phase and one compute-stream reader fence cover the batch. The uploader stages immutable source descriptors into pinned RAM, waits for old slot readers, uploads banks on its separate stream, then records one ready event. Entries publish only after ready. Shrink/reset/reclaim/teardown still drain this event before changing buffers.

The host mapping remains a stable DMA source. A reusable scratch map determines changed contiguous ranges; only those ranges transfer during reservation/publication/identity repair. Initial allocation/restoration still performs a full upload. This reduces mapping bytes but does not eliminate host map reconstruction or guarantee fewer CUDA API calls for scattered updates.

## Scheduling

When the current CPU job has started, optional future-layer admission may use half of its estimated remaining turnaround window. Require the full conservative upload estimate plus margin to fit: zero, one or two experts are possible. A missing early reader fence permits zero early work. An active CPU job is overlap opportunity, not evidence of idle PCIe or RAM bandwidth.

All admission paths, including post-join and between-invocation prediction, share a byte budget per approximate model pass: max(one complete expert, min(16 MiB, cache bytes / 128)). Credits do not accumulate. Actual traffic charges padded complete-expert bytes. Each pending job holds at most two experts/8 MiB (one larger expert remains allowed); paths without a measured active window submit at most one expert. This bounds optional traffic but does not establish that it is free or fully hidden. A known insufficient window or exhausted credit defers hints without consuming them; rejected hints cannot stall later work.

Current resident hits are explicitly protected. An early reader-fence snapshot follows routing/input readiness but precedes the current FFN: prior readers have retired, and current readers cannot use excluded victims. A pending job's fence is never re-recorded. The first job and post-join admissions retain the normal stream fence. Publication still waits for all bank copies, and the reusable host mapping source is fenced before mutation.

## Verification

Direct parent execution, no Luna. Check CPU deltas, other GPU use, RAM, paging, clocks/temperature before builds/tests. Preserve the baseline binary and shared libraries for comparison.

Add focused checks for recent-history decay/topic shifts, exposed-cost weighting, one-off forecast rejection, actual two-entry uploads, reduced mapping bytes, and numerical execution with prediction/mixed routes. Exercise existing batch, identity, failure/retry, release and growth fixtures where applicable. Do not hide the documented unrelated broad baseline CUDA failures.

After numerical checks, compare the same saved approximately 16k conversation with two prior exchanges, warm-up and three cached seeds. Keep context=65536, ubatch=512, cap=2048 MiB, threads=8, no speculation. Hold requests under heavy background load, monitor throughout, report changed output lengths and unequal conditions. Judge useful throughput and exposed join time alongside hit share, uploaded bytes, batch size and mapping bytes. A gain is not assumed.

## Status

The first candidate passed focused numerical checks but failed the live performance goal: 33.51 t/s versus contemporaneous preserved baseline 35.66 t/s (earlier quieter baseline 38.43). It increased uploads/admission overhead without increasing GPU hit share. That evidence motivated the policy corrections above. Pre-correction source snapshots and incremental correction diff are preserved under `.skills/benchmarks/2026-10-15-resident-reuse/policy-fix/`.

Correction build, default, numerical batch and prediction checks passed. The live fixture then failed more severely: cached weighted 27.48 t/s, GPU route share 12.4%, only 38 promotions in 61,884 layers, despite a full 1,035-slot cache. No contemporaneous baseline replay followed. The new 32-token break-even rule and conservative sparse-sample marginal estimates can make replacement mathematically impossible; first-upload setup contaminated recurring policy-cost learning and amplified the lock-in. Initial CUDA histogram coverage was 9/41, but host observations also existed (10,240 positive candidates), so the CUDA counter alone must not be described as missing history for all other layers.

This implementation is uncommitted and NOT accepted as an optimization. The server stopped with exit 0. Parent review of a smaller corrective design is required before further production edits or a new live benchmark. Full attempt results and paging qualifications are in `.skills/benchmarks/2026-10-15-resident-reuse/RESULTS.md`.


## Second correction in validation

The bounded stable horizon now follows the effective memory of the existing 128-pass half-life accumulator (about 185 passes), instead of the arbitrary 32-token cutoff. Sparse-sample CPU savings use the observed exposed average bounded by turnaround, not an uncalibrated factor of one half; measured cardinality differences still refine it. A realistic occupied-cache test uses the failed run's measured host/DMA/policy costs: a 20% route with 60 us exposed savings can replace a 3% incumbent; the same route with only 30 us savings correctly rejects, as do low-frequency and oscillating near-equal candidates. Cold setup is separated from recurring upload costs.

The user also requested investigation of t=8,tb=8 versus t=8,tb=16. Source review found that two-to-four-token hybrid work could grow the persistent team to sixteen, leaving inactive workers hot-spinning during later eight-thread decode. Inactive workers now park on a separate enable/shutdown condition. Existing ownership/generation locking remains. Before/after exact-source reproduction, width transitions and parked destruction passed; see `THREADS.md` for call paths and measurements. No MTP or VRAM budget increase is involved.

Second-correction build, default, numerical batch and prediction checks passed. The fresh matched fixture comparison is running with tb=8, preserved baseline tb=8, and the same candidate tb=16. No performance conclusion or commit is authorized by numerical passes alone.
