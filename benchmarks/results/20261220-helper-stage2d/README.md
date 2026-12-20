# Stage 2D · IQ5R TP1 recovery

Workstation GPU 1 (R9700, 0000:18:00.0) only. Same [image, model,
draft and memory settings](../20261220-helper-stage2c/global.json).
See [setup](../../../upstream/iqr-preview/README.md). Run from the
worktree root without IQR overrides. Performance screens only.

## Configured ceiling

At ef2b78ad run `bash upstream/iqr-preview/run-tp1.sh short-ceiling`
then substitute `long-ceiling`. Only max_model_len changes. Both use
4.5 GiB FP8 KV, 2,176 block, 34,816 retention, eight slots, HC and
BF16 DFlash2 width three. [Short](short-ceiling.rows) · [Long](long-ceiling.rows).
One fresh engine per arm. Warm at each concurrency then generate 256
tokens each. TPS includes prefill and queueing.

| Ceiling | C1 | C2 | C4 | C8 bursts | Solo C# 768 | Target mean | Draft replay mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 132.9 | 222.4 | 321.7 | 434 / 436 / 435 | 145.9 | 17.41 ms | 2.26 ms |
| 262,144 | 64.7 | 115.9 | 187.9 | 264 / 265 / 267 | 70.3 | 41.79 ms | 2.29 ms |

All 53 text hashes agreed including warmups and repetitions. A
separate repeat used HIP events around 230 target and 231 draft
replays. The difference is concentrated in target replay. Kernel
totals on a separately traced fifth target step were 13.78 and
13.05 ms ([short](short-ceiling.json), [long](long-ceiling.json)).
Profiler timestamps overlap and can exclude launch costs. Clock
files list completed work rows, VRAM and GTT bytes, core Hz, power
in µW and reported memory clock about once per second.

## Expert gather

At 852df6cd use `gather`. [Graph comparisons](gather.rows) use random
activations and changed, repeated, zero and restored routing inputs.
Labels -1 and 0 mean torch and StillDeadcode scatter/inverse gather.
Positive labels give FP32 accumulation lanes using native order
and local inverse gather. Disable contraction for separate product
rounding. Four lanes matched PyTorch in every tested cell. Other
non-reference arms had mismatches. At M4 order and gather took
8.77 vs 65.75 µs averaged over two 200-replay brackets.

At b4f89d38 use `lane4-ceiling` at 262,144. Scope is TP1, 256 experts,
top eight, 1–32 rows and 2,048 output columns. Larger rows use torch.
[Model receipts](lane4.rows) matched all 53 baseline text hashes.
C8 reached 325.5 / 328.0 / 329.9 TPS vs 264.1 / 265.3 / 267.4. Solo
coding rose to 86.9 TPS and mean target replay fell to 32.80 ms.
[Trace](lane4.json) had 1,620 events vs 2,340. Preserve torch as a fallback.
