# Muse TP2 cache selection • 31 December 2026

See [dynamic fleet KV](FLEET.md) for the separate experimental build and hardware gates.

On two R9700s use the verified 2.14 returning build with dynamic fractional
INT4 on 13 global layers and INT8 on 39 sliding layers. The writer calculates
scales and fractional offsets from each group of 32 channels at runtime.
There is no calibration file. [Range clipping failed development](FOLLOWUP.md).
See the [original comparison](MEASUREMENTS.md) for historical controls.

## Select and verify

Follow [the TP2 build](../CONCURRENCY.md) with prepare_concurrency.py
--tp 2 --returning. This includes muse-g32.patch. Rebuild the matching
architecture, grouped head, generic and RDNA4 libraries together. Compare
[asset pins](assets.json) before launch. The previous INT8 source tree can
still be prepared with --returning --no-muse-g32. Never mix plugin trees.

From the repository root, preview or export the [bundle](../../../performance/README.md).

```sh
python3 tools/performance.py --model "$RAD" --assets "$ASSETS"
python3 tools/performance.py --model "$RAD" --assets "$ASSETS" --experimental --format bundle
```

The plan does not start an engine. Keep the emitted environment and mounts.
Auto requires the matching core, two supported cards, 32 GiB available
host memory and the registered model digest for rendering. Use default disk
vision or explicitly disable patches. A name alone is a preview. The old
bundle stays INT8. TP1 and unknown checkpoints get no automatic G32.

* G32 sets RAD_MUSE_GLOBAL_KV=g32. Check 32.50 KiB global pages per rank
  and INT8 windows. The YAML i8 field governs the latter. A process-wide
  setting requires compatible files for every alias.
* To roll back on the matched build, start fresh with --route int8 and
  unset RAD_MUSE_GLOBAL_KV. For the higher-memory control use --route bf16.
  Discard old KV snapshots when changing layouts. Warm up again.
* The IQ4R flagship has [independent quality evidence](FOLLOWUP.md).
  [Five smaller releases and Trial 535](variants.json) each matched 13/13
  target-only vs draft outputs at C1/4/8, 96 greedy tokens each. Run
  variant_screen.py with separate tags and clean servers. This tests parity
  within a file. Do not infer equal model quality or long-context coverage.

## Fleet rehearsal

[Measurements](lockin.json) used isolated authenticated loopback, TP2,
adaptive DFlash2 width 15, 1,024-token chunks, exact resume and a shared
32-slot limit. The two vision files have different weights. Both towers
start on disk. With 30 + 1 GiB of host prefixes, 40 + 8 tip checkpoints
and a 55 GiB service limit, all five image reads returned the intended
references and colors. Peak sampled unit memory was 46.07 GiB, minimum
available host memory 9.13 GiB, service swap zero. A 44 GiB limit failed
the host guard at 30 + 1. Keep the guard. This is a machine-specific
budget. The portable single-model profile uses 12 GiB.

Across 32 short histories, two 156-token return waves averaged 241.4 wall
tokens/s with 6.67 s median first token. All 96 outputs including priming
matched the previous G32 run. The mismatch fields in the receipt compare
against INT8. Those continuations can diverge. All 122 short fixed-length
outputs matched prior G32 across C1 to C32, including both C32 passes
(1,036 and 1,042 aggregate tokens/s). These are separate workloads.

For a shared project, run shared_workspace.py OUT with this directory
and its parent on PYTHONPATH, following the [warm harness](../WARM.md).
The 28 + 1 GiB test seeded 259,328 tokens once and appended distinct tool
histories. Each return produced 156 tokens. Peak active counts reached
8, 16 and 32 with zero new preemptions. At C32, 8,311,296 of 8,335,352
prompt tokens hit cache. Peak logical utilization was 97.8%. This reuse
test cannot establish capacity for unrelated cold histories.

| Returning clients | Aggregate wall tokens/s | Median first token | P95 first token |
|---:|---:|---:|---:|
| 8 | 100.8 | 5.09 s | 9.21 s |
| 16 | 159.3 | 3.88 s | 9.72 s |
| 32 | 141.5 | 10.24 s | 22.56 s |

## Active global KV under pressure

Exact resume restores inactive prefixes. Upstream sparse streaming remains
off. The optional active-host.patch instead maps aligned parts of global
KV into GPU-addressable pinned host pages. Attention reads them directly
without dropping tokens or changing precision. Window and draft stay on
device. It is a fixed placement, without dynamic hot-page migration.

Build separately with --tp 2 --returning --active-host. Do not substitute
this binary in the pinned fleet. Use one fixed nonelastic-budget model
with device virtual memory, no flexible fleet reserve, TP2 G32, and no
sparse stream. Set RAD_MUSE_ACTIVE_HOST_MIB=256 per rank only for the
pressure arm. Unset for control. Range 0 to 2048 MiB plus at most one
granule per full layer per rank for alignment. The host admission check
charges both ranks. Inspect the mapped bytes and final kv_full plan.
A pre-extension planning message can understate the resulting capacity.

Use warm_agents.py OUT 4 36 1 with a fresh endpoint per run, 65,536
context, 1,024-token chunks, C4, 1 GiB prefix and 8,860 MiB GPU budget per
rank. Alternate arm order. Compare input hashes and all token IDs using
warm_scores.validate_pair. The unrestricted control removes the cap.

| Run | Global token capacity | Peak active on return | Cold wave s | Return tokens/s | Median first token s |
|---|---:|---:|---:|---:|---:|
| Capped A | 45,504 | 1 | 44.71 | 94.81 | 2.83 |
| Mapped A | 174,560 | 4 | 48.34 | 147.85 | 1.16 |
| Normal VRAM | 262,288 | 4 | 44.89 | 159.95 | 1.08 |
| Mapped B | 174,560 | 4 | 48.49 | 142.61 | 1.50 |
| Capped B | 45,504 | 1 | 44.89 | 94.65 | 2.83 |

The extension mapped 260 MiB per rank after rounding. Mean return rate
rose 53.3% while the cold wave took 8.1% longer. All 752 generated tokens
per run matched the first control. These comparisons used the same
experimental binary before a final guard rejecting a non-virtual fallback.
Keep mapped pages off when the active set fits. The dual-model fleet
broker can resize its VRAM grants and is excluded from this experiment.

The guarded build linked successfully and passed a fresh two-rank launch
and 16-token smoke check with both mappings confirmed. This last check
only covers startup and generation. The paired timings above remain the
pre-guard measurements.

## Follow-up for flexible TP2 fleets

[Dynamic active host KV](TP2.md) passed the hardware gate for a specific
two-model configuration. This supersedes earlier advice to leave active
host KV off for that pair. The fixed extension and sparse streaming stay off.
