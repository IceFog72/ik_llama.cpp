# Continuation: MoE residency versus local PolyStrata

This is assistant-written context, not a new user instruction. Verify restrictions
against the chat. The user requested rounding up with12% session budget left.

Goal remains incomplete: match or beat actual PolyStrata decode on a16k initial
prompt and two retained-history messages; support65536 configured context without
OOM. 1024MiB was an OOM workaround, not a required budget. More host RAM is
acceptable. All new performance behavior must be enabled by --moe-resident.
Bare flag means auto; N means MiB cap. Keep explicit numeric caps bounded.

Repo /home/icefog/LLMText/ik_llama_ft.cpp, HEADa59f30e2, dirty/uncommitted.
Preserve unrelated .gitignore and untracked MOE_EXPERT_CACHE_GAP.md. No commits.
Full results and flags: docs/moe-resident-polystrata.md. Acceptance ledger:
/tmp/ik-longctx-investigation/GATES.md. Raw artifacts:
/tmp/poly-vs-ik-20261012/. Local Strata HEAD03108653; actual implementation is
/mnt/Kingstone_SSD/PolyStrata/src/poly/, not historical Strata paths in old notes.

User explicitly assigned production code/reasoning to root and builds/tests/model
execution to Luna only. Existing agent /root/luna_validation owns that work.
User authorized stopping original server, sequential comparisons, then restoring
its exact settings. Original argv/cwd: user-launch.json in artifact directory;
environment capture was restored then deleted because it contained API secrets.
Server restored PID3429346, /health ready on8080 (Luna); argv/cwd match capture
(root independently checked /proc). Rebuilt executable SHA starts7c4ee007,
core limit0. All benchmark processes stopped. Original flags are not best candidate.

New long-context production changes, already built and numerically checked:
- include/llama.h, common/common.cpp, src/llama-model.h/src/llama.cpp:
  model residency opt-in gates placement and MTP output-memory optimizations.
- src/llama-load-tensors.cpp: eligible CPU-MoE predictor placement.
- src/graphs/build_qwen35.cpp: selected-logit target projection, all hidden rows,
  K/V-only MTP warmup; dependency-bearing reshape aliases are required.
- common/speculative.cpp/common.h: embedded predictor ubatch<=32, no second
  auto residency cache, owned CUDA option text survives temporary settings and
  stage copies. Previously dangling text corrupted offload-batch-size=16.
- ggml/src/ggml-backend.cpp and ggml-moe-resident-ffn.inc: actual-expert capacity
  bound instead of two working sets; minimum512MiB free reserve.
Prior dirty work includes unified CLI, small-window complete-FFN CPU/GPU execution,
optional adaptive/background caches, and prefetch integration. Preserve it.
Generic backend failure propagation is a correctness fix outside opt-in gating.
New public model_params field changes ABI; clients need rebuilding.

Passed Luna verification: server+test builds, cache/CUDA checks, actual-GGUF MTP
warmup/full KV exact66,316,060bytes, next draft hidden/logits exact, selected-logit
target hidden exact; logits NMSE0 atub3 and4.57288e-8 atub32 with same top1.
Option lifetime/staged-copy regression passed. Root git diff--check passed.
No runtime residency-off regression and no near65k actual prompt have run.

Best clean fork: fork-auto-ub512-wgt16-mtp1-t8tb8, warm40.485/39.021,
pooled39.74, client29.41/28.43; GPU5414MiB; cache931slots/
1697MiB; GPUrefs150883/CPU118877; weight H2D55.13GB over three turns.
Flags in launch.json: t8/tb8, ub512,wgt16,CUDAoffload-batch-size=16,no-mmap,
auto/layout,MTPn_max1p_min0,ctx65536 plus user KV/placement/sampling options.
Baseline original noMTP/cap1024:29.75/30.52warm. Poly default:39.9/40.0;
same-physical-GGUF repeat poly-samefile-flat-history:39.7/45.3, pooled42.27.
Thus decode parity is NOT established; better client throughput is insufficient.
Adaptive t8:38.90pooled; t16/tb8:38.09; both worse. MTP3p_min.75t6:38.32.
Suffix3/MTP3p_min0:30.57 due low acceptance. Suffix7 OOM due442.5MiB recurrent
checkpoint plus predictorKV52MiB after sizing. Suffix3 checkpoint191.25MiB;
~63MiB prompt checkpoints in logs are host serialized state, distinct allocation.

Protocol: prompts16000/16297/16586,cached0/15995/16292,256outputs,seed42,
same sampling. Fold reasoning_content+content into plain assistant history.
Earlier unflattened-history runs dropped reasoning and are excluded. Two GGUF
files hash-identical but separate inodes; same-file repeat avoids pagecache issue.
Private Strata routing profile copies only; original pack untouched.

Userspace perf is SEPARATE from clean timing run; do not compare profiled speed.
4478samples: libggml59.2%, libgomp31.4% (barrier spinloops), libcuda6.7%;
sampler<1%. ExpertCPUQ4_K/Q5_K kernels32.8%combined exclusive. Spin samples
do not prove removable elapsed time. GGML_EXPERT_CHUNKING and OPENMP are ON;
do not claim per-layer pthread creation. GPU decode IS active atub512:
completeFFNscheduler handles windows1–16 separately from generic CUDA batch
heuristic. Prompt offload requires batch*8>=threshold*256; compileddefault32
needs1024; runtime16 needs512. Both target/predictor logs confirm16.

Next action after user resumes: choose one concrete source difference to implement
and measure, then repeat paired benchmark. Existing Poly Guesses policy uses
cumulative confidence and measured window/draft costs; fork MTP3 fixed floor is
not equivalent. Existing spec-autotune stage.n_max overwrites its proposal and
feedback precedes commit costs; not fixed. SharedGPU FFN overlapsCPU in Poly,
but fork graph expands routed branch first and synchronizes GPU before CPUsubmit;
safe overlap requires route event before sharedGPU work and allocator lifetime
review. Neither change is implemented. Sampling is not the measured hotspot.
Then runtime-off regression, near63k prompt smoke, finaldocs and preserve/restore
user server around any further benchmark. Do not launch new runs without honoring
the user's request to stop this session's experimentation.

Operational cleanup issue: failed old ub1536 MTP run produced a21.6GiB root-owned
core under /var/lib/systemd/coredump/, basename
core.llama-server.1000.6edbfafa208f4e12a3a7b15a97eff1e4.3367218.1791755280000000.zst.
Luna reported execution safety-layer rejection of exact cleanup (rm-f style blocked).
Do not circumvent or remove unrelated cores. Later owned runs use RLIMIT_CORE0.
Report this unresolved artifact separately at close.
