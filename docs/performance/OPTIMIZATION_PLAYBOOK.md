# Performance engineering playbook

Use this when bringing up a new card, model, engine revision or workload. Start with a decision such as “Which configuration serves the most coding agents within our first-token budget?” Define the acceptable latency, memory margin, quality contract and comparison metric before tuning. If a limit is unknown, report the trade-off instead of inventing a production threshold.

## First 15 minutes without a GPU

1. [Choose the engine](../getting-started.md) and identify the exact checkpoint or RAD2 bundle, target and assistant precision, tokenizer, template and adapter. Read the model's own build guide. A vLLM overlay does not patch the standalone executable.
2. Read the [transfer matrix](TRANSFER_MATRIX.md), [catalog](../diagnostics/RADIANCE_PERFORMANCE_CATALOG.md), [known issues](../known-issues/README.md) and [archived experiments](../research/MR_ARCHIVE.md). Find the last working configuration, a negative result and a workload close to yours. Check why the last experiment stopped.
3. Inspect [registered settings](../../performance/registry.yaml) and evidence from the repository root. These commands inspect local files without starting a server.

```sh
python3 tools/radiance.py profile --list
python3 tools/radiance.py optimize --help
python3 tools/radiance.py test pr --dry-run
python3 tools/radiance.py qualify release
```

4. Copy the [handoff template](CAMPAIGN_TEMPLATE.md) to private scratch. Identify the cheapest observation that could change the decision. If a prior run answers the question on the same stack, use it and cite its receipt. Repeat only affected comparisons or required qualification gates.

## On a different GPU

The current [resolver](../../tools/performance.py) matches KFD target 120001, gfx1201 and the vendor and device IDs in the registry. It also checks topology, VRAM and host RAM. Its sysfs view can include devices outside a visibility mask. An unrecognized GPU may be omitted entirely. An explicit PCI selection can fail. A fallback contains no tuned settings. Never substitute an R9700 ID, bypass the check or accept a different visible card by accident.

* Inventory the assigned hardware with its vendor tools. Record physical IDs, usable memory, driver, supported instructions and datatypes, compute target, link speed and width, CPU affinity and NUMA. Verify the container maps the intended devices and peer access works in each direction. Record clocks, power, temperature and competing work without changing host policy.
* Confirm the engine, compiler, built GPU code objects and plugins actually support the target. Start from that backend's supported baseline. If unsupported, document the missing build target or kernel and hand off a porting decision. Do not install drivers, flash firmware or change the host to make a benchmark pass.
* For a supported port, use explicit isolated configs until new hardware recognition, memory checks, model and topology rules, renderer and rejection tests exist. A registry edit alone cannot add a backend. Keep R9700 controls unchanged. Test unknown cards, mixed pairs, insufficient memory, stale artifacts and invalid overrides. Follow [new architecture qualification](../numerical-assurance/FUTURE_ARCHITECTURES.md) and the [registration checklist](../../performance/README.md#add-or-update-a-profile).
* For another vendor, preserve the workloads, metric definitions and numerical contract. Replace ROCm-specific launch, telemetry and dispatch checks with verified equivalents. Report any unavoidable differences in the comparison.

## Work in order of likely payoff

| Priority | Evidence to collect | First experiment |
|---|---|---|
| P0 · Is the control sound? | Request IDs, completion lengths, cache hits, precision and actual per-rank kernels | Repeat the same warm control. Resolve drift, unexpected fallback or truncation before tuning. |
| P1 · Slow first token | Queue wait, scheduler chunks, prefill rate, cache hit and device utilization | Hold admission fixed and try adjacent batch-token budgets. Then test admission separately. |
| P1 · Slow decode | Per-stream rate, target step time, accepted tokens per verification and time per emitted token | Compare target-only, fixed depth and one adaptive rule on the same bundle. |
| P1 · Capacity or throughput | Active vs queued, KV pages, preemptions, headroom, wall TPS | Compare topology and cache placement before writing kernels. |
| P2 · Measured hotspot | Device time by shape, launch gaps, collectives, vocabulary projection and memory traffic | Reuse a supported fused path, layout, shared head, graph shape or placement. Confirm it was selected. |
| P3 · Remaining material bottleneck | Share of end-to-end time and credible gain after overhead | Bound one isolated candidate, compare math, then retest integrated only if promising. |

Use the workload to reorder P1 and P2. A site consuming 5% of end-to-end time can save at most 2.5% of elapsed time if made twice as fast with no other changes. Summed overlapping device events do not establish this share.

### Architecture checklist

| Feature | Check before choosing the next trial |
|---|---|
| Dense or looped | Physical vs executed layers, KV ownership per pass, activation bandwidth and repeated reductions. Parameter count alone is a poor capacity proxy. |
| MoE | Active experts, routing distribution, group size, per-rank packing and expert residency. Compare device-only with bounded RAM placement before disk. Record transfer, CPU, I/O and swap. Distinguish weights from KV. |
| Full attention, GQA, sliding window | Count KV heads by rank, bytes including scales and alignment, full-history layers, window rings, draft pages and snapshot pools. Test beyond the first window rollover. |
| MLA, sparse selectors, recurrent hybrids | Include latent rows, selector state, convolution and recurrence. Verify prefix producers, chunk boundaries and exact restored positions. Confirm streamed attention is implemented for the descriptor. |
| FP8, MXFP4, NVFP4, IQR | Identify original weights, activation type, scale granularity, transforms, packing and accumulation. Separate checkpoint conversion, dequantization and genuine native execution. Time casts and layout work. |
| Large vocabulary or drafter | Measure head and reranker cost, sharing eligibility, sharded logits, communication and memory. Record proposed and accepted tokens by position when available. Exact verification must retain its target contract. |
| Adapters | Check modules, tensor counts, rank, alpha, transform basis and shard offsets. Repeat off/on/off/reload and mixed base/adapter rows. Separate cold load from steady state. |
| Multi-device | Check model and draft shard divisibility, local vs global shapes, replicated buffers, communication path, peer traffic and synchronization. A loaded plugin can still lose selection. |

## Minimal useful benchmark progression

1. **Screen.** On authorized idle hardware, start a private service with a known rollback. Verify its identity, output and logs. Warm each measured shape, including graph capture or JIT. If reproducing a historical run, retain its exact warmup protocol and label differences. Start with one solo request and a busy batch at the expected input/output lengths. A portable example is 512 fresh input and 128 output per client. Use 384 or more outputs to expose sustained decode where practical.
2. **Compare.** Freeze prompt IDs, output budget, EOS and sampling policy, adapter, cache state, model, image, device placement and CPU budget. Alternate control and candidate or bracket with a second control. Report run order. Vary one factor at a time. If testing two complete profiles, label both changes. Keep profiling off in timed runs. For noisy or promising cases use at least three paired waves where practical, show spread and preserve failed attempts.
3. **Scale only where informative.** Try C1, 2, 4, 8, 16, 32, then 64 or 128 if useful. Independently probe 8K, 16K, 32K, 64K, 128K and 256K **total** only within model and resource limits. Reserve output inside the total. Start at C1 per length, then double concurrency toward the boundary. Stop at resource guards, repeated queueing, failure or clear saturation. Never claim an untested cell. Add natural coding, reasoning and tool requests and separate repeated-prefix and fresh-distinct runs.
4. **Compare topology fairly.** Establish TP1 on one card. Compare TP2 against two isolated TP1 replicas at equal total client counts and the same total host budget. Pin replicas to disjoint physical cards and ports. Warm both and split unique requests evenly, including a realistic skew check if routing matters. Use one synchronized wall interval from first submission to last completion. C1 uses one replica. Never double a solo measurement to report dual throughput.
5. **Confirm finalists.** Test a held-out task, representative sustained wave and relevant [correctness and deployment gates](../maintenance/VALIDATION_WORKFLOW.md). Record the first observed limit, safe rollback and unresolved uncertainty. Screen results remain exploratory.

### Measure the outcome users experience

* Report aggregate output TPS as completed output tokens divided by wave elapsed time including queue and prefill. Count failures, cancellations, short outputs and retries separately. Client share divides by submitted clients. For decode TPS report how the first burst and final token were treated. Aggregated share and stream speed answer different questions.
* Report TTFT, queue wait, inter-token latency and end-to-end time with sample counts, medians and p95 where meaningful. Label server vs client timing. Separate uncached prefill work from wall time. Include proposed, accepted and emitted tokens and verifier cost. Acceptance alone can improve while performance deteriorates.
* Track submitted, peak running including prefill, actual decode overlap, queued, preempted and completed requests separately. For continuous workloads include arrivals and departures. Distinguish scheduler limits, planned KV tokens and physically sustained capacity. Record per-GPU used and reserved memory, host peaks, swap, cache evictions and relevant PCIe, collective or disk costs.

## Decide when to stop

The following are prioritization heuristics for an improvement over the matched control, never correctness or release thresholds. For rates use (candidate/control − 1), for latency use (1 − candidate/control). Compare gains to control drift first.

| Measured gain | Default next step |
|---|---|
| Above 10% | Confirm on a held-out workload and investigate transfer. |
| 5–10% | Usually pursue if representative and maintainable. |
| 2% to below 5% | Prefer cheap configuration changes or widely reused paths. |
| Below 2% | Usually stop. Document any capacity, tail latency, energy or cumulative benefit that justifies continuing. |
| Within noise, reversed ordering or failed correctness | Keep the control. Repeat only if a small, specific check can change the decision. Preserve the negative result. |

Stop when remaining candidates lack a plausible material payoff, when practical limits are reached or when the change needs a separate architectural decision. Do not turn a performance screen into an unlimited numerical investigation. At handoff, record rejected ideas and what new evidence would justify reopening them. Update the model guide, [catalog](../diagnostics/RADIANCE_PERFORMANCE_CATALOG.md), transfer matrix and measured profile together where applicable. Keep research opt-in and preserve the old profile for rollback.
