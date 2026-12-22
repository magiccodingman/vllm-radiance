# Performance campaign record

Copy this form into a new investigation directory. Keep raw prompts, private model paths, unredacted logs, environment files and credentials outside Git. Link sanitized summaries to the [catalog](../diagnostics/RADIANCE_PERFORMANCE_CATALOG.md). Leave missing observations explicitly unmeasured.

## Before running

- Decision, representative traffic, primary metric, allowed latency/resource envelope, correctness reference and stop conditions
- Closest historical positive and negative results, differences in this deployment, and one test that could change the decision
- Code SHA, engine and ABI, image digest, build target, drivers, compiler, plugin digests and selected kernels
- Model and tokenizer revisions, artifact hash, draft bundle, quantization and scales, adapter rank and targets, template and seed
- Assigned GPU IDs, usable VRAM, host memory budget, CPU allocation, topology, peer connectivity and permitted test window
- Immutable control, exact candidate delta, commands, cache and warmup plan, run order, cleanup and restoration checks

## One row per measured arm and workload

| Run / arm | TP or replicas | Input + output | Submitted / active / overlapping / completed | Cold or reused | Output TPS / stream TPS | TTFT p50 / p95 | Correctness | Evidence |
|---|---|---|---|---|---|---|---|---|
| Control | | | | | | | | |
| Candidate | | | | | | | | |

Retain individual waves, timing units, wall interval, output lengths, failures and retries. Include queue wait, uncached prefill, ITL, draft acceptance by position, verification cost, per-rank peaks, host resource pressure and evictions when relevant. Record exact reasons for untested cases.

## Handoff

- Measured effect, variation and costs, including workloads that regressed
- Passed, failed, pending and inapplicable checks with evidence and reasons
- Decision and scope, chosen profile, reproducible invocation and rollback
- What failed, what was ruled out and what could reopen it
- Last completed run, interrupted work, active processes and lease disposition, restored endpoint verification
- Smallest remaining useful test, or reason to stop. List any decision requiring separate authority. A handoff grants no GPU access or production change.
