# Muse Efficient • batch sensitivity on a single R9700

Compare the same engine and prompt across scheduling conditions before deciding
whether a new release made numerical behavior worse. Old output is a control,
not a mathematical oracle. This check does not measure answer quality.

## How to reproduce

Use the [private hardware procedure](README.md) with the original TP1 text DF file
and auto.so. For each arm start with a fresh server, run one of these clients,
save its JSONL to a unique file and shut the server down. Use only one GPU.
For the paired check compare two runs **from the same panel**.

```bash
python3 client.py muse-int4-efficient-tp1-auto continuations >auto.jsonl
# Restart with tp1-serial.yaml, still mounting auto.so
python3 client.py tp1-serial continuations >serial.jsonl
python3 continuations.py auto.jsonl serial.jsonl
```

Repeat with heldout in place of continuations. All calls use temperature zero,
96 forced tokens and top-five scores. Discovery uses 192 and 2,304 input tokens,
trial 70 and tasks 0–7 (4 omitted). Held-out uses 384 and 2,560, trial 147 and
offsets the indices by eight. It varies histories within the same four task
templates. Each length tests solo twice, four simultaneous requests, reversed
submission and different peers. Client order cannot guarantee internal row order.
The first different ID is scored at the same preceding history. Offsets are
zero-based, gaps are the top two reported log probabilities subtracted.
After a fork, later tokens cannot establish the first cause.

## Results

[Sanitized evidence](../../benchmarks/results/20261229-standalone214/continuations.json).
Counts are exact 96-token pairs, including overlapping comparisons of the same histories.
The additional peer-only contrast reuses the two mixed waves.

| Arm | Solo repeat /2 | Solo vs mixed /4 | Reversed /8 | Peer swap /2 |
|---|---:|---:|---:|---:|
| nt13 • 2.13 target | 2 | 0 | 5 | 2 |
| nt14 • 2.14 target | 2 | 2 | 6 | 1 |
| ng14 • 2.14 target without new windowed decode | 2 | 2 | 6 | 1 |
| nd13 • 2.13 DFlash2 auto | 2 | 0 | 4 | 2 |
| nd14 • 2.14 DFlash2 auto | 2 | 4 | 6 | 2 |
| nc14 • 2.14 auto, 4,096 checkpoint interval | 2 | 3 | 6 | 1 |
| nf14 • 2.14 fixed shared head | 2 | 2 | 6 | 1 |
| ns14 • 2.14 auto, one active slot | 2 | 4 | 8 | 2 |
| hd14 • held-out auto | 2 | 2 | 7 | 1 |
| hs14 • held-out one active slot | 2 | 4 | 8 | 2 |

**Use tp1-serial.yaml for controlled comparisons, not general traffic.** It changes
only max-num-seqs to 1. DFlash2 and prefix reuse stay enabled. The same release and
mode matched all 32 paired 96-token traces and top-five lists with serialization
versus 26/32 token matches with normal auto. The median of the slowest server-reported
completion per four-request wave rose from 2.24 to 4.42 seconds (12 waves per mode).
These times include logprob collection. Repeated samples are correlated. This is
a bounded workaround. It neither proves mathematical accuracy nor fixes concurrent
arithmetic. No live configuration changes.

The target-only arm already diverges. On 2.14, target-only and DFlash2 agreed on
17/28 full traces. All 28 winners in the target-only traces followed their reported
ranking at every sampled step. A verifier bug is not established. In the ng14
scratch build only, exclude GQA16 from cAttnDecodeH128Gqa16wI8 in r4d_rows.cpp,
recompile that object and relink libr4d with the original toolchain. Confirm the
windowed specialization disappears from selection. All 28 first-score lists still
matched nt14 and none matched nt13. Changing the checkpoint interval or selecting
fixed shared depth also failed to eliminate forks. Keep the new path.

For a concurrent fix, trace the first fork with identical token IDs and **actual**
per-step row, checkpoint, decode/verification width and kernel selection. Pin one
factor at a time and require the same score change on replay before modifying
arithmetic. These HTTP trials cannot distinguish scheduler effects from a particular
reduction or state restoration. No TP2 extrapolation.
