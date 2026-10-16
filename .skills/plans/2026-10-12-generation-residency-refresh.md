# Generation residency refresh

Direct request: `--moe-resident auto` should update before each generation.
User controls rebuilding; no builds or inference tests run for this patch.

Acceptance:
- Server signals each response once after prefill, including follow-ups/regen.
- Automatic and MiB-capped modes remeasure after the next real graph allocation.
- Disabled/fixed-legacy modes do not change execution.
- Budget includes the old cache as reclaimable space and respects the MiB cap.
- Complete-expert capacity is bounded by actual layers/experts and bytes, not 2*top_k.
- Retain fitting slots; grow for >=64 MiB benefit, shrink to new budget immediately.
- Resize restores valid identities from authoritative host weights, hottest first.
- CPU/I/O finish and CUDA captures invalidate before cache addresses can change.
- Persistent KV/recurrent state and logits are not resized or altered.

Implementation seams:
- server_slot flag resets on every launch; hook after actual prompt evaluation.
- llama API synchronizes readbacks, scheduler prepares refresh/invalidation.
- pending refresh rejects graph reuse and survives reserve/measure operations.
- scheduler checks capacity after real graph-arena allocation, before compute.
- first/no-cache allocation measures actual free VRAM lazily on eligible FFN.
- complete-cache sizing is pure; offsets/slots applied only for new allocations.

Source review: hook/reset/guard references checked; slot-byte sums <= budget;
new CUDA invalidation precedes scanner cache frees; resize preserves identities.
`git diff --check` passed. Build/runtime correctness and performance unverified.
Backups: .skills/benchmarks/2026-10-12-generation-residency-refresh/before/.
