# IQR numerical campaign on one and two R9700s

Baseline [continuation probes](CONTINUATIONS.md) on the original Efficient
TP1 text DF artifact and R9700. Apply the [investigation playbook](../../docs/numerical-assurance/INVESTIGATION_PLAYBOOK.md).
The earlier serial option is a control only.

For the refreshed flagship, see [concurrent inference](CONCURRENCY.md) for
the additional admission rule, physical gates and two-rank fusion. The results
below describe the earlier artifact and remain historical controls.

## Completion criteria

* Reuse the same raw histories and compare 96 committed greedy IDs with a common
  target reference. Reject any fork on repeated, mixed, reordered or changed-peer
  submissions, with and without DFlash2. Require the same for the held-out panel.
* Require genuine concurrent work. Identify score drift separately and test
  cache and chunk boundaries. Report performance and avoid adopting a slower
  mode silently. Keep previous measurements and experimental controls.
* Qualify each topology separately. Keep the live service and historical pin unchanged.
  The TP2 follow-up used a separate owner authorization.

## Isolated build and regression commands

Follow [the kit](README.md) at 9de96b5faed138c869a36611e8f269d229454c4c.
After prepare.py and **before** building, apply the following in a new OUT.
This modifies the standalone scheduler, gfx1201 library and grouped INT4
head for the entire build. Never share this binary or plugin home with
other models or the normal deployment.

```bash
patch -d "$OUT" -F0 --batch --forward -p1 < "$kit/invariance.patch"
```

Rebuild radiance, libr4d and grouped.so. Mount auto.so for both profiles,
the original mix-efficient-df.rad, INT8 KV, 32 sequence slots, one GPU,
fresh cache per arm. Use the private authenticated loopback procedure.
Keep separate capture directories, saving stderr and stdout of each server
as server.log and the matching client JSONL as results. For each of
continuations, heldout, wide and fan run one fresh process per profile.
For example, inside the arm's directory run
`python3 "$kit/client.py" tp1-target fan >results`.
The draft profile is muse-int4-efficient-tp1-auto. Then from their parent:

```bash
python3 "$kit/gate.py" target/results draft/results held-target/results held-draft/results
python3 "$kit/wide_gate.py" wide-target wide-draft
python3 "$kit/wide_gate.py" --fan fan-target fan-draft
```

Require successful exits and no runtime errors. IVSTEP reports the sequence
count and first sequence's draft depth from the ordinary planner, excluding
pipelined plans. It witnesses physical batch planning without logging content.
Inspect the streaming drain too. Use a fresh draft arm and run client.py with
the draft profile and these arguments, in order, against both builds.

```text
1,512,128,21 1,512,128,22 2,512,128,21 4,512,128,21 8,512,128,21 16,512,128,21 32,512,128,21 32,512,128,22
```

## What changed and why

The Qwen4 approach transferred at the level of fixed-history comparisons,
first differing rows, dispatch and reduction order. Its vLLM hooks do not
execute here. Preserve the old control even when it disagrees with itself.

* Separate prompt chunks from decode, admitting one prefill per step.
  Keep concurrent decode and interleaving. A first version accidentally
  stopped after one running sequence. Discarded despite apparent consistency.
* Use one attention split so peer count cannot change partitioning. This
  can be expensive over long histories. No claim it is individually necessary.
* On the first verified token after 2,304 inputs, the first embedding row
  matched but the layer-zero query row differed before RoPE or attention at
  widths one and sixteen. The IQR GEMV and WMMA paths have different folds.
  Route narrow plain and gated products through tiles, rebuilding all four
  HIP parts. The first single-part build left query divergence.
* Route the packed INT4 vocabulary through grouped WMMA also at widths 1–4.
  The ten-token screen before this still differed in top scores on all five
  comparisons. Afterward all five matched. The embedding and NVFP4 paths stay intact.
* At C32, aggregate verify width can leave the narrow band. Bound linear
  proposals to floor(64 / active sequences) minus the base row. At C32
  the target can still verify one draft per request. If a proposal would
  exceed the cap, defer planning until commit. Capping the advance plan
  alone produced a three-versus-two publication error as C32 drained in
  streaming run iv29. Preserve the engine's strict publication check.

## Evidence on AI Deploy GPU 0

[Receipts](../../benchmarks/results/20261229-iqr-invariance/). Exact
means generated IDs **and** the five reported candidate IDs and log
probabilities on every step. These are finite public-output checks,
not full-vocabulary equality or a high-precision accuracy claim.

| Panel | Target vs draft exact | Within each mode exact |
|---|---:|---:|
| Discovery, 96 tokens | 28/28 | 16/16 |
| Held out, 96 tokens | 28/28 | 16/16 |
| Wide, 24 tokens, C32 and 2,065-token tail | 38/38 | 2/2 |
| Uneven 384–435 inputs, 96 tokens, C1/8/16/32 | 57/57 | 25/25 |

The two 96-token C4 panels include overlapping peer contrasts. Discovery
and held-out reuse four task templates. The wide negative control had 31/38
ID matches and 6/38 top-five matches before the cap. The previous
[control](CONTINUATIONS.md) had 17/28 ID matches across modes on discovery.
The 11,760 cross-mode positions include repeated inputs. C4 results predate
the above-four cap, which cannot apply to those waves. Reused target-only
captures where there are no drafts to cap. The wider draft captures use the
corrected planner. Diagnostic builds used constant-false GEMV branches,
removed in the source patch, and incremental relinks of the pinned build.

## Streaming and disposition

Same prompt hashes, explicit 512 in / 128 out, temperature zero. These
are whole-wave output tokens divided by wall time, including prefill.
Old b1 is the archived matched 2.14 control. This is a cost screen on
one R9700, not randomized timing or a long-context throughput claim.

| Concurrent | Stock TPS | Candidate TPS |
|---:|---:|---:|
| 1 | 64.38 / 66.84 | 64.44 / 65.84 |
| 2 | 93.62 | 91.83 |
| 4 | 152.53 | 143.74 |
| 8 | 230.09 | 210.26 |
| 16 | 280.04 | 249.37 |
| 32 | 299.35 / 301.34 | 287.13 / 286.98 |

For each repeated (trial, thread) compare the complete streamed ID digest
to its first occurrence. Stock changed 20 of 32, candidate zero. Median
per-user C32 decode fell from about 16–17 to 12–13 TPS despite faster
median first token. Keep this as an explicit numerical build.

In runs.json the labels are scratch captures. iv22/23 are draft/target
discovery, iv24/25 held out, iv26/27 uncapped wide and target. These
use concurrent. iv31 is the fan target with the intermediate cap64
(no draft), iv32/33 are corrected fan/wide draft, iv34 streaming.
The latter three use capfix. All use alltile.so and group.so in place
of libr4d.so and grouped.so respectively. The peak plan records
[request count, first draft depth]. Drift tuples are [thread, trial, C].
The archived b1 uses stock kernels.

## TP2 follow-up

[Dual-GPU receipts](../../benchmarks/results/20261229-iqr-tp2/). Same isolated
numerical binaries, no further kernel changes. Substitute tp2-target and
muse-int4-efficient-tp2-auto in the procedure above. Use two R9700s with
the same device order and exact TP wire. The two configs differ only in
num-speculative-tokens (0 or 15). Do not use a pair of independent servers.

The recording test passed 1,230 assertions including all 52 layers,
the 10,240/9,728 split of the FFN, shared head and negative control. The live
server reported the two weight shards at 7.36/7.11 GiB and half the vocabulary
on each rank. The recording test checks partition geometry. Hardware checks
exercise the resulting computation through the API.

Captures du03/04 are discovery draft/target, du05/06 held out, du07/08
wide, du09/10 fan. Run IDs in runs.json identify the exact inputs and
outputs by digest. Use du11 for the streaming candidate and the archived
2.14 b2 for the stock control. Check the two result files with
`python3 "$kit/stream_gate.py" b2/results du11/results`. This gate compares
repeated thread digests within each arm, requires matched inputs and fails
on any candidate drift. A different output from stock alone cannot determine
correctness when stock changes its own output across concurrency levels.

### Why GPU count matters

Check for batch invariance at fixed tensor parallelism. Separately compare
the same target-only histories across TP1 and TP2 using continuations.py.
For streaming compare each thread digest at the same wave, trial and
concurrency across GPU counts. See cross_topology.json. The two topologies
do not give identical outputs. Even the stock builds differed. Exact wire
preserves the values transmitted. It does not undo rounding when the output
and down projections produce rank-local partials before reduction. The
Muse plugin declares those reductions only for world size above one and
can fuse them with normalization. This is a plausible cause, not an isolated
first divergent operator. Pin TP degree for reproducibility. Requiring the
same outputs across rank counts would need a separate arithmetic contract.

This evidence covers the Efficient text artifact under greedy generation
only. Trial 535, vision, unrelated IQR formats, 256K contexts and stochastic
sampling have not been qualified by this campaign. No service restart.

### TP2 results, 2026-12-29 UTC

All four panels reproduced the TP1 table's **within-topology** pass counts
on TP2. 151/151 target versus draft pairs and 59/59 repeat contrasts in
each mode matched through all reported scores. 11,760 paired token positions.
The C32 planner witnessed 32 requests with one proposal each. The new
streaming gate found 0/32 changed digests, down from 9/32 on stock.
Both C32 waves drained cleanly. All 54 local PR groups passed.

| Concurrent | Stock TP2 TPS | Numerical TP2 TPS |
|---:|---:|---:|
| 1 | 121.09 / 269.48 | 111.81 / 113.85 |
| 2 | 175.51 | 162.95 |
| 4 | 280.01 | 259.95 |
| 8 | 422.42 | 370.62 |
| 16 | 502.28 | 433.97 |
| 32 | 528.49 / 524.14 | 494.07 / 493.15 |

Same units and input hashes as the TP1 streaming screen. C32 aggregate
fell 6.2%, median per-request decode fell from about 30 to 23 TPS and
median time to first token improved from 3.34 to 2.58 seconds. The second
C1 prompt needed 615 draft tokens (88 accepted) versus 225 (105 accepted)
on stock. Output trajectories can change. Do not attribute the entire
difference to kernel speed or project the outlier onto other prompts.

Across GPU counts only 16/56 target-only continuations agreed (4/28
discovery and 12/28 held out), with zero complete top-five matches.
Streamed cross-topology digests agreed in 38/96 cases versus 26/96 stock.
Keep the numerical build explicit. Do not mix TP1 and TP2 in one
reproducibility pool. The next independent question is whether rank-local
rounding can be reconciled without giving up TP2 throughput. A useful
first check would compare the first sharded output projection before
and after reduction on matched inputs.
