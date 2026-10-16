# Resident wavefront acceptance record

User objective: implement the missing pieces toward approximately 40 warmed
decode tokens/s before another build or test. User also requested notification
before Luna tests so competing applications can be closed. Parent owns code;
Luna owns builds/tests. This record is continuation context, not additional
user instructions.

Checkpoint: 0e4e40b0 on ft-slice-a-profiler. The source written after it is
unbuilt and untested. No performance improvement or correctness claim yet.

Source implementation:

- Qwen target MTP windows of 2/3/4 tokens use two ordered contiguous groups.
- Group FFNs have separate descriptors and one CPU invocation owner. Other
  group tail plus next-layer GPU head can run while that invocation executes.
- Graph order is fixed before allocation. Graph replacement fences GPU users.
- Both groups' K/V destination offsets are registered and patched on reuse.
- MRoPE axes are sliced correctly. Same-layer recurrent state stays ordered.
- Per-step SSM/conv ledgers use disjoint slices; group boundary SSM state is saved.
- Actual route learning uses original window token offsets. Combined forecast
  accuracy requires both observed groups; unobserved all-GPU routes are omitted.
- Forecast protection lasts through the last group. History decay counts unique
  layers, so splitting does not double retention of old experts.
- Runtime whole/halves selection uses completed CUDA stream timestamps, including
  CPU/router gaps, final GPU work and output copies. Collection never adds a
  wait; unfinished events cannot be reused by an asynchronous later decode.
- Target/predictor share one native team per CUDA device. Admission owns the
  whole job; bounded idle spin avoids sleeping every layer. Affinity restores
  after explicit per-job masks. Long idle periods sleep; teardown joins workers.
  Ready workers enter/retire via atomic epochs, not a per-worker mutex. All
  existing workers acknowledge even a reduced-thread job, so late inactive
  readers cannot access a later job's metadata. Epoch and completion counters
  have separate cache lines; sleeper publication uses a total-order handshake
  and only the final completion notifier takes the mutex.
- Tagged one-token cached FFNs may use the existing Turing graph replay path.
- New-policy allocation/execution failures reach callers, rather than silently
  recording a graph with missing storage or continuing with invalid results.
- All behavior remains gated by auto/numeric-cap residency and profiler=new;
  unsupported model/layout/callback cases retain whole-window construction.

Static review closed in source: group windows require exactly two ordered
partitions of the same UP/GATE/DOWN banks; the second group requires a live
qualified first group. Ordinary repeated groups reject both descriptors.
CPU retirement precedes scratch reuse, and refresh/scan waits background DMA.
Mode replacement fences prior GPU users; the allocator sees the final order.
Shared-team admission includes graph-plan preparation and scratch resizing,
not only worker dispatch. Epoch publication and destructor joins preserve job
lifetime. Explicit affinity masks restore per worker. These are source-based
checks, not executable proof; the numerical/live gates below remain unrun.
The original 40 t/s goal remains active until live evidence supports it.

2026-10-14 verification: Luna built server and fixture in mtp-wavefront/attempt1;
default/layout/batch/prediction passed. Wavefront failed three whole-reference
comparisons in the4-token/all32routes-same-expert mixed-quant case. Attempt2
kept those assertions and independently ran native halves: bad0 for each layer;
whole-vs-halves differences exactly1401/980/1401; original_bad_gpu0. Source IQK
requantizes Q4_K/Q5_K at32rows, which only the whole CPU reference crosses.
Reference now uses native groups at the same strict tolerance, with additional
whole equivalence checks below threshold. Attempt3 built the completion-event
selector and passed default ownership checks. Wavefront execution/native-group
checks passed but the additional native whole/group assertion failed. Attempt4
isolated all18 failures to CUDA reference rows of the invalid-ID route; source
IQK CUDA kernels return without writing negative-ID rows. The extra assertion
now compares only defined GPU rows, while the primary resident comparison still
checks every invalid row against CPU zeros. Attempt5 passed wavefront with0
failures; replaywidths1/2, group_layers42, head_overlaps24, deferred_layers37,
gpu_splits67. No full-model run yet. Latest source builds and focused gates
pass; full-model correctness and ~40warmed emittedt/s remain unproven.
Attempt4 verified dynamic dependencies resolve to this repository's libllama.so
SHA41c9607b61b3e6e95bacb3f4cc746f88019fdf0b479f903db70be4b711a488dd
and libggml.so SHAad47ab09322a4ca0e6c11d5b114fde15204b8bf22371bb50c3887e6d9f3a8731.
Server executable SHA alone is unchanged across shared-library source rebuilds.

First full-model run: configured65536ctx, actualprompt15962,16threads active,
then firstgeneration crashed at CUDA pad.cu F32-input assertion. Wavefront was
padding the F16 FA mask directly. Source now casts F16->F32 before PAD and back
to F16 afterward; all source F16 values are exactly representable through F32.
Added real CUDA whole/split FA fixture, including exact causal-mask offsets and
-inf/padding checks, to close the missing attention seam in synthetic gates.
New mask fix/fixture await build. No output or throughput result from failedrun.
Ownedserver/sampler stopped. New attempts must retain failedrun provenance;
don't benchmark until crashhandler/startup active paging have settled.

Attempt8: corrected actual256-key-padding and Q4_0 K/Q4_0-or-Q8_0 V attention
fixture passes. Full-model shortcanary310prompt/323emitted tokens completed,
2coherent paragraphs,76.5%draftacceptance,15.32emittedt/s. Actual16nativeworkers,
GPUshare41.4% (routedrows),12516realhead_overlaps. Hardware GPU samples33-39%,
CPU~11logicalcore-equivalents, desktopWarp~65-75%onecore. CPUjoin1162us vsCPU
completion1213us pergroup; mostCPUwork still exposed. Initialwhole/halves event
calibration210570/208993us selectedhalves; no challengerecheck within183draft
calls because interval256. Source nowmatchesStrata mode recheck4->64backoff,
EMA regular.125/behind.5, resetsbackoffonwinnerchange, logsrechecks. Unbuilt.
Parent held16kbenchmark and stopped extra duplicate agent activity; ownedcanary
server272175/sampler272451 were leftidle pending orderly cleanup before rebuild.

Attempt9 built corrected selector. Same310prompt canary243output17.65emittedt/s,
MTP104/139accepted. Selector rechecks bothways and primarily useswhole after
warmup (5248invocations,9696token_layers,800split-group invocations). Answer
failed2paragraph/factconstraints; Luna stoppedchain, no16k/repeatedmsgproof.
Ownedserver293407/sampler293617 gracefullystopped; current no llama-server or
CUDAcomputeapp observed. Current user saysGPUwas100%before and nowunused;
do notdismiss baseline or blameflags/desktop as establishedcause.

Verified actuallaunch contains -cuda offload-batch-size=16; bothcontexts log
cuda_params/offload_batch_size16. CUDA model weights1961.7MiB/offload42of42,
CUDAFFN replay active, targetGPUroutedrows~38%, physicalGPU31-36% duringrun.
CPUjoin~1.56ms vsCPUcompletion1.62ms; mostCPUworkexposed. CUDA notdisabled.
SOURCE omission: ggml-moe-resident-ffn.inc:478 unconditionally dispatches new
policy to new_compute BEFORE old foreground-fill latency profiler (lines525+).
New.inc:686 sends cachedrows toGPU; everymissingrow toCPU at691/729. Its
cpu_cost isused forcacheadmission, notCPU-vs-GPUcurrent execution. Background
promotion affects FUTUREtokens; cannotrescueGPUidle duringCURRENTmisses.
Theoldpath profilesq=numberofcurrentmissesfilled andexecutedonGPU; thatworking
decision wasnotcarriedover to newpolicy. NativeCPU executor stillGGMLphase
barriers/chunk scheduling; atomics/pipeline do notremove1.6mscriticalCPUwork.

Next concretecode task: restore measured foreground GPU-miss execution decision
inside new capped/VMMcachepath, borrowing oldactualq profiler semantics.
Don't togglef.new_policy/calloldexecutor blindly: old storage isoneflatpool,
newlayoutusesper-bankVMM storage andasynchronousuploadownership. Preserve
current hit/forecast slots, teacheractualIDs, CUDAcapture fences, fullcap,
and CPUjob/RAMDMAownership. Defaultold/off remainunchanged. Add native CPU/GPU
row proof forGPUfilledcurrentmisses andforegrounderror/retry, then Luna builds
and shortcanarybeforeexpensive16k. No furtherpendingLuna run now. Userwarned
weeklyquota<10%, preserveevidence andavoidblindtests/flag sweeps.

Written but unrun checks:

- Default policy/CPU checks, layout, batched reference arithmetic, prediction.
- New --cuda-resident-wavefront fixture for widths 2/3/4, mixed/merged banks,
  partial GPU hits, mask/scatter, cross-group head overlap, failure/retry.
- Whole versus split recurrent kernels: outputs, final states, every SSM/conv
  checkpoint over three successive windows, with sentinel ledger rows.
- Persistent worker epoch reuse with thread-count changes and concurrent
  target/predictor admission to the shared team.
- Two unequal quantized graph plans on the same CPU backend enter concurrently,
  exercising scratch growth under the job lease and native-result equivalence.

Required live proof after readiness notification:

1. Fresh resource preflight; no competing CUDA compute, low competing CPU and
   active paging; PID-bound sampler covers every request. Close apps via user.
2. Luna builds actual server + focused target, records source/binary identity.
3. Focused numerical/ownership checks pass before any throughput run.
4. Live target logs prove real head overlaps and selected whole/halves modes,
   active prediction, and actual 16-worker configuration.
5. Configured context 65536, neutral ~16k prompt + real chained follow-ups,
   two-paragraph useful answers; request-3 regeneration/repeated state reuse.
6. Confirm context-reset re-arms adaptive growth and subsequent generations
   respect the ubatch ceiling and expert cap. No empty/garbled output.
7. Measure warmed decode, not prompt ingestion or speculative draft rate. Only
   approximately 40 emitted tokens/s under quiet observed resources proves
   throughput completion. If below it, inspect the new waits and implement the
   remaining measured bottleneck before another build/test iteration.
