# IQR single-GPU numerical campaign

Baseline [continuation probes](CONTINUATIONS.md) on the original Efficient
TP1 text DF artifact and R9700. Apply the [investigation playbook](../../docs/numerical-assurance/INVESTIGATION_PLAYBOOK.md).
The earlier serial option is a control only.

## Completion criteria

* Reuse the same raw histories and compare 96 committed greedy IDs with a common
  target reference. Reject any fork on repeated, mixed, reordered or changed-peer
  submissions, with and without DFlash2. Require the same for the held-out panel.
* Require genuine concurrent work. Identify score drift separately and test
  cache and chunk boundaries. Report performance and avoid adopting a slower
  mode silently. Keep previous measurements and experimental controls.
* Use GPU 0 only. TP2 requires a separate campaign. Do not change the live
  service or the historical pin.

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

**Stop at TP1.** On new authorization repeat the same gates on TP2 with the
TP2 variants, verify the asymmetric trellis partition and rank reductions,
and compare TP2 against its own target control before comparing to TP1.
Use fresh warm/cold captures and test the streaming drain. Do not assume
TP1/TP2 identity. Trial 535, multimodal paths, stochastic decoding, other
IQR layouts, arbitrary prompt chunking and long contexts remain outside
this evidence. No production override or service restart.
