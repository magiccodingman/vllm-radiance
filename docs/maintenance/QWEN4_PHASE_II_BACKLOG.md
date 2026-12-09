# Qwen4 Phase II evidence and remaining qualification

Phase II capacity, host and NVMe KV, and operating-profile work remains
paused. IE-025 reached its research review gate. IE-026 continues
[packaged numerical assurance](../numerical-assurance/MODEL_QUALIFICATION.md)
on [draft !106](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/106).
The following receipts apply to their measured images, checkpoints, and
profiles. The release and adoption approval gates still apply.

## Preserved work

| Workstream | Evidence already available | Remaining qualification |
| --- | --- | --- |
| Reusable capacity harness | The retained draft includes fresh and fixed-corpus waves, token-count checks, scheduler timelines, manifests, and matrix replay. Its live round-trip used 2,048 input and 32 generated tokens. [Harness and receipts](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/d72e84a467fd8d7f788aa038cc55a60d9a587b88/docs/maintenance/QWEN4_SERVING_CAPACITY.md) | Qualify the production-shaped matrix and reusable profile schema, including memory-tier identity, active and preempted requests, correctness outcomes, and long-running coding/tool workload results. Preserve the independently reviewable harness in [draft !60](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/60). |
| Upstream reconciliation | The stack and tracked sources are recorded in the [upstream registry](../../.radiance/upstreams.yaml). The [adaptive verification source audit](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/708ad860d3f18e007ba6bfa4f5da100de928108d/benchmarks/results/20261205-qwen4-phase2/adaptive-verification-source.json) separated scheduler width lookup from per-request trimming. | Refresh upstream status on resumption against the actual target revision. Review deferred changes using measured blockers and preserve exact provenance. Adaptive speculation has source evidence and needs a qualified serving candidate. |
| Native AMD MXFP4 and DFlash2 | The [AMD profile and experiments](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/56105666e70270f85fa6386c382aeff3356f918d/docs/maintenance/QWEN4_AMD_MXFP4.md) retain pinned checkpoint and serving evidence, including AMD target and FP8 draft on TP1. [IE-025 evidence](../../benchmarks/results/20261207-ie-025/README.md) covers independently certified QSA, GDN and shared-expert operations and scoped serving parity. | Qualify the final packaged profile with exact target-only/speculative controls, native MTP fallback, BF16 and FP8 drafter comparisons, relevant widths and adaptive policy where applicable. Capture verifier costs and acceptance by position. Eager prefill plus FULL decode parity does not cover captured prefill or a new model. |
| Disk-backed Engram | Reader qualification covers the [packaged AMD fixture](../../benchmarks/results/20261204-qwen4-candidate/quark-integrated-engram-reader-image.json). The [AMD soak sample](../../benchmarks/results/20261204-qwen4-candidate/quark-integrated-engram-activity.json) saw 16 active rings and 11 direct checkpoint descriptors per worker. The [overlap comparison](../../benchmarks/results/20261204-qwen4-candidate/engram-prefill-overlap-comparison.json) retained the negative result. | Test sustained cold and warm behavior, worker/queue settings, safe host-memory reclamation and interaction with qualified host KV under the final AMD and FP8 reference profiles. Engram table reads are a separate operation from KV restoration. |
| Device FP8 KV | The [matched budget comparison](../../benchmarks/results/20261204-qwen4-candidate/device-kv-capacity.json) measured 2.5 versus 4 GiB per rank. At 8,192 prompt tokens, peak active grew from 8 to 9 of 16 submitted. At 32,512, 65,024 and 130,048 input tokens, the observed peaks stayed 3, 2 and 2. | Establish safe KV headroom, graph/workspace peaks and actual capacity for the final pinned TP1/TP2 profiles. Repeat with fresh and reusable prefixes. |
| Host KV correctness and capacity | Historical concurrent host restore passed [5 of 8](../../benchmarks/results/20261204-qwen4-candidate/host-kv-concurrent-restore.json) at 12 GiB. A distinct unpacked GDN trial passed [1 of 8](../../benchmarks/results/20261204-qwen4-candidate/graph-triton-unpacked-hostkv-resume.json). [IE-024 matched controls](../../benchmarks/results/20261207-ie-024/fixed-norm-hostkv-assessment.json) preserved the separate reference mismatch, including device arms with no host transfer. The [fresh AMD 128K host/device A/B](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/d72e84a467fd8d7f788aa038cc55a60d9a587b88/benchmarks/results/20261205-qwen4-serving-capacity/amd-mxfp4-tp2-128k-c2-host-vs-device.json) matched six outputs and showed two active requests in both profiles without a measured capacity gain. | Keep [draft !61](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/merge_requests/61) as the restoration investigation. Run pristine device and host restore arms on one packaged image, then qualify each required attention and recurrent state class under non-speculative and speculative serving. Positive transfer counters alone cannot qualify restoration. |
| Disk KV restart | The [FP8 non-speculative TP2 restart](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/d72e84a467fd8d7f788aa038cc55a60d9a587b88/benchmarks/results/20261205-qwen4-serving-capacity/fp8-nvme-concurrent-restart.json) read 437,944,320 bytes, reused 10,560 tokens on each of two active requests, and matched the device reference. The [AMD matched-arrival restart](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/56105666e70270f85fa6386c382aeff3356f918d/benchmarks/results/20261205-qwen4-phase2/amd-tp2-nvme-matched-order.json) had filesystem reads and valid controls but failed exact output in both arrival orders. | Reproduce the contrasting receipts on the intended stack and resolve AMD first divergence before assigning a usable disk-KV budget. Qualify restart, concurrent restoration, storage contention with Engram and stop/reclaim behavior on the production candidate. |

## IE-025 handoff boundaries

- Carry the canonical QSA reference and the stock receipts as separate
  regression arms. The [matched substitution test](../../benchmarks/results/20261207-ie-025/qsa-peer-geometry-matched-toggle.json)
  holds both the model and focal history fixed. The nine-site chain
  restores placement invariance at two held-out packed sizes. It also
  changes committed target behavior relative to stock. Preserve reference
  hashes and reject out-of-scope geometry. The research overlay has no
  qualified production dispatch.
- Separate packed prefill producers from verification and state restore.
  A token match alone cannot close a raw-logit or restored-state gate.
  The [GDN live TP1 factorial](../../benchmarks/results/20261207-ie-025/gdn-full-width-live-m8-factorial.json)
  reports verifier differences despite matching emitted tokens. The
  [AMD TP2 captured shared-expert trial](../../benchmarks/results/20261207-ie-025/shared-down-tp2-captured-prefill.json)
  provides a scoped operation witness. Neither result qualifies the
  integrated speculative or host/NVMe profile.
- Budget the cost of exactness before scheduling the full capacity
  sweep. The [QSA cost pair](../../benchmarks/results/20261207-ie-025/qsa-bundle-stock-cost.json)
  measured about 34–39% additional forward time at its tested
  geometry. The [grouped snapshot trial](../../benchmarks/results/20261207-ie-025/qsa-bundle-breakdown-and-grouped.json)
  regressed request wall. Retain both experiment diffs in the
  [performance catalog](../diagnostics/RADIANCE_PERFORMANCE_CATALOG.md).
- Start any resumed campaign with the packaged device-only control.
  Qualify storage restores with matched producer histories and positive
  transfer receipts. Set the final target/speculative contract before
  the throughput and concurrency matrix. This keeps prior capacity
  receipts attributable to their original profiles.

## IE-026 dependencies for resumption

- Preserve the [packaged layer-2 QKVZ witness](../../benchmarks/results/20261208-ie-026/packaged-layer2-qkvz.json)
  and the [native replay](../../benchmarks/results/20261208-ie-026/packaged-layer2-qkvz-native-replay.json)
  separately from IE-025's historical sealed bundle. The current
  packaged inputs differ before QSA, and transplanting historical seals
  does not qualify the packaged producer or verifier.
- Restart capacity work only after pinning an integrated serving arm
  with exact controls appropriate to its numerical contract. Preserve
  [Qwen3.8 MTP divergence](../../benchmarks/results/20261208-ie-026/qwen38-mtp-matched.json)
  and the [Flash-Next fresh holdout stop](../../benchmarks/results/20261208-ie-026/flash-next-fresh-holdout-stop.json)
  as cross-generation qualification gaps. Their profiles remain outside
  the Qwen4 capacity result.

## Measured 256K boundary

- AMD TP1 with 4 GiB device KV and FP8 DFlash2 width one completed two single-request waves with 261,120 input tokens and 128 generated tokens. TTFT was 85.8–89.9 s, decode was about 100.5 TPS, and aggregate output was 1.40–1.47 TPS including prefill. This is single-request feasibility for that pinned profile. [TP1 receipt](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/d72e84a467fd8d7f788aa038cc55a60d9a587b88/benchmarks/results/20261205-qwen4-serving-capacity/amd-mxfp4-tp1-fp8-draft-256k-c1.json)
- AMD TP2 completed two single-request waves with 262,016 input tokens and 64 generated tokens. The measured wave was 122.96 s TTFT, 20.14 decode TPS and 0.51 aggregate TPS. The separate 261,120-input retrieval gate passed structured JSON and failed the plain exact-format response on trailing punctuation. No concurrent 256K qualification follows from these tests. [TP2 generation](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/d72e84a467fd8d7f788aa038cc55a60d9a587b88/benchmarks/results/20261205-qwen4-serving-capacity/amd-mxfp4-tp2-256k-c1.json) · [Retrieval gate](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/d72e84a467fd8d7f788aa038cc55a60d9a587b88/benchmarks/results/20261205-qwen4-serving-capacity/amd-mxfp4-tp2-long-context-retrieval.json)

## Resume order after authorization

1. Pin and reproduce the packaged correctness baseline. Reuse existing request, graph, GDN/QSA, tool and structured-output regressions. Keep device-only KV as the paired restore control.
2. Qualify the host and disk restoration modes independently. Preserve exact restart receipts, transfer activity, failed gates and applicability boundaries.
3. Compare bounded DFlash2 precision/width candidates, Engram placement, and device KV budgets. Advance candidates to integrated tests after matched correctness and workload timing.
4. Measure the final operating envelope for TP1 and TP2. Include 8K through 256K as applicable, client concurrency 1/2/4/8/16, measured active overlap, reserved output tokens, sustained coding/tool workloads, resource peaks, and the first repeatable limit. Keep single-stream decode and end-to-end aggregate TPS separate.
5. Publish machine-readable operating profiles, exact build and runtime pins, repeat commands, rollback evidence, and the final Phase II PDF. Any deployment proposal goes to the established management review gate.

The final profiles and Phase II PDF are pending that campaign. This
backlog preserves the historical qualification boundaries for review.
