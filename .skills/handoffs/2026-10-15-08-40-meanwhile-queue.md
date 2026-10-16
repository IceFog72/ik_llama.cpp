# Handoff 2026-10-15: meanwhile-swap queue (Strata port, no twin)

## What changed (uncommitted, branch ft-slice-a-profiler @ 0e4e40b0)
- Stashed prior broken attempt: `broken twin+admission attempt 2026-10-15` (foreground twin + sync admission, OOMed canary).
- New design: bounded meanwhile upload queue, depth 8, on existing worker/stream. No twin, no merge/tag changes.
  - `ggml/src/ggml-backend.cpp`: `upload_copy`/`queued_promotion` named, `upload_waiting` deque, worker drains via publish handshake (`upload_queued` false + `upload_recorded` notify), `finish_upload` drains all, `publish_upload` hands next victim FIFO, destructor notifies both CVs.
  - `ggml/src/ggml-moe-resident-new.inc`: `resident_promote` reserves victims while uploads fly (slot layer=-2 immediately); `resident_prefetch_prediction` same gate; `new_compute` non-blocking publish loop (EventQuery only).

## Proven
- `test-moe-resident` gates: dispatch/batch/prediction/wavefront all PASS, zero assertion changes (promotions=6 alive in batch fixture).
- Build: `-j4` nvcc Error 255 (parallel OOM); `-j2` works.

## Not proven
- 30k throughput / 80% GPU. Server building (`sh_13e0cb94e001Jg5R9sQjiqyuQE`). VRAM clean (no compute apps).
- Prior OOM: startup `initial_free=169 MiB` with ctx 65536 + KV-hadamard; verify before 30k run.

## Next
1. Start server (port 18893, same flags), sampler by PID, canary, then 30k with SM% tracking.
2. Compare refs-share + fills against pre-queue baseline.

## 30k results (server_mq, PID 2183588, port 18893, left running)
- Startup: initial_free ~1.7-2.4 GiB, hybrid gpu_layers 5-8/41, cache=1014 MiB slots=519. Last run's 169 MiB was environmental.
- Cold canary (30420 prompt + 100 gen): prefill 423 t/s, decode 17.4 t/s. Resident: gpu_share=8.0%, promotions=0, rejected=37.
- Warm regen (KV cached 30415 + 121 gen): 16.3 t/s. Resident: gpu_share=21.7%, promotions=472, rejected=2092, cpu_wait=1806 us/layer.
- pmon SM%: prefill avg 5%, decode-cold avg 2.2% (sparse samples).
- Verdict: queue works (472 fills, 0 failures), stability restored, 16-17 vs 10.1 t/s baseline. 80% GPU NOT met: limiter is now admission economics (4.4:1 reject ratio) + CPU-bound decode, not upload serialization. Next levers: profile bootstrap / history-gate tuning (needs user call: pollution risk).
