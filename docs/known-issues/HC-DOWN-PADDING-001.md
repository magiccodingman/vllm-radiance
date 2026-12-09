# HC-DOWN-PADDING-001 — padded decode changes stock HC down projection

**Status** · Reproduced and causally isolated for one Qwen4 AMD MXFP4 TP2
decode witness on gfx1201. A guarded exact route reproduced the
intervention. Full eager and serving parity remain open.

The graph padded one scheduled token to M20 while eager used M1.
Both ranks had identical focal normalized inputs. The retired
comparison of a single top-k index obscured a tied maximum in the
graph scores. Check all maximum-score tokens before attributing output
differences to sampling.

The [checkpoint-backed factorial](../../benchmarks/results/20261208-ie-026/qwen4-stock-hc-projection-factorial.json)
reproduced each frozen result with the exact activation and width.
Eager and graph were exact at fixed extent. The M20 projection differed
from M1 in one BF16 word. The [causal substitution](../../benchmarks/results/20261208-ie-026/qwen4-stock-hc-word-causality.json)
changed the first differing emitted token and preserved all nonfocal
controls. Later logits and tokens still differed from eager.

The [exact owned-row screen](../../benchmarks/results/20261208-ie-026/qwen4-hc-owned-row-screen.json)
preserved peer output, injection and padding at both row placements.
Its candidate executes stock for the packed output and replaces only
the owned low-rank row using exact M1 arithmetic. It added about
0.023 ms to graph replay for this isolated projection. The
[guarded live route](../../benchmarks/results/20261208-ie-026/qwen4-hc-owned-exact-serving-witness.json)
reproduced the word substitution at one authenticated position.

Treat this as a down-projection shape witness distinct from
[HC-up placement](HC-UP-PLACEMENT-001.md). Use frozen scores and
ownership, validate two placements and restored replay, and measure
end-to-end decode before changing a serving profile.
