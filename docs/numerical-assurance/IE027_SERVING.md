# IE-027 practical serving candidate

A12 is suspended at 7df0c1c932b43e7a853fbee6d86491c599d3209d.
The two-line worker edit stays in its original worktree. No replay outputs
are inputs to this candidate.

## R181 · Owner accepted the explicit formatting contract

See the [current recommendation, caller examples and rollback plan](IE027_RC1.md).
The original unconstrained 8192 first-line regression remains failed
outside the approved guarantee. No raw client behavior has changed.
The earlier hold below is historical. No merge or deployment is authorized.

## R179 · Decision for the owner

**Hold for the raw completion contract.** This is the opt-in R169
package for ai-deploy. No merge, default change or deployment.
See the [gate ledger](../../benchmarks/results/20261218-ie027/draw/review-r179.json)
and the receipts in R169–179 below.

| Requirement | Observation |
| --- | --- |
| Weighted decode, including reasoning | 152.45 and 151.86 TPS on two DFlash2 starts, 77.92 direct |
| Standard response agreement | 207/207 on both starts against direct, 40/96 concurrency records had visible content |
| December C# quality | 37/42 graded correct per mode, all 42 paired answers and finishes matched, 1.58× request-time speedup |
| Historical execution | December 9 binding 12/12 in both invariant modes. December 5 cross-check 6/12. Keep the separate binding stock comparison in R125 |
| Regression | 72/72 matched per lane, plus 24/24 seeded natural requests across 15 cases |
| Context | Two active at 130,816 input + 256 output per request. First-token delay up to 73.78 s in these pairs |
| Tools and retrieval | 110 short and 12 long tool checks passed. Explicit raw JSON and regex passed all 12 body and streaming cases |
| Unconstrained raw 8192 | **Failed.** Correct code embedded in prose and reached length. Native chat and explicit regex returned the bare code and stopped |

Use one active slot for interactive evaluation and two for throughput.
Submitting more work adds queue delay. The 128K capacity result covers
short reserved output. Reduce input to reserve a longer response.
Use the R113 profile sequence with the two overrides below. The tests
cover TP2 AMD Quark MXFP4 with FP8 device KV, BF16 disk Engram and
FP8 DFlash2 width three. No host KV or native MTP claim.

**Owner decision required.** I recommend making explicit structured
output the supported raw exact-format route and retaining the unchanged
unconstrained case as a reported failure outside that guarantee.
This would change acceptance. Until approved, the failure remains
blocking. R166 shows the model preferred the prose token on the
original input. A hidden grammar, request rewrite or output stripping
would change raw API semantics. If the existing guarantee must stand,
keep the release on hold and scope a model-level intervention with
fresh quality comparison. A new speed run would not resolve this.

The Qwen4 registry has 42 entries with passing evidence out of 45.
LFM3, host KV retention and native MTP were not run in this profile.
The wider release registry includes separate legacy-package checks,
generic launcher commands and unrelated model coverage. The Qwen4
runs are related evidence for the generic commands, not identical
invocations. The two registries overlap. Neither total supersedes
the raw control or authorizes deployment.

### Verify the R169 package

Use the R113 file order through joint, then append
`compose.ie027-queue.yml` and `compose.ie027-ties.yml`. Omit the HSA
override. Confirm the [checkpoint fingerprints](../../upstream/vllm-qwen4-engram/ie027/checkpoints.sha256)
as in R123. Check the installed images from the repository root.

```bash
set -o pipefail
d=upstream/vllm-qwen4-engram/ie027
ssh ai-deploy "sudo -n docker image inspect --format '{{.Id}} {{json .RootFS.Layers}}' 69627fa234b6 e0545b47edc5 5f703a41e230 5f00c2afaadc 9499a4711677 261e427d618b 06c64520c3f4" |
  python3 "$d/check_image_chain.py" --through R169
```

The [manifest](../../upstream/vllm-qwen4-engram/ie027/image-chain.json)
records the packaged derivatives of R141 and R149 followed by R169.
These use Dockerfile.gate8 and Dockerfile.mixed_gate in mixed_qsa,
then Dockerfile in qsa_ties. The earlier mounted trials did not
exercise the packaged images. All seven retained IDs and their
ordered layer digests verified on ai-deploy. Each derivative adds
one layer, ending at 59. All thirteen recorded build inputs match
their Git revisions. Missing, extra, reordered, wrong-ID and changed
input controls failed. The default R111 check still ends at R61.

Dropping only the ties overlay selects the earlier queue experiment.
For actual restoration follow R111 below and verify the original
d08e2271326f endpoint before releasing the lease.

## Historical decision at R136

**Hold for review.** R62 restored four concurrent cases and R66 matched
them again in the full speed workload. R66 weighted decode reached
152.37 TPS including reasoning. R67 shows why speed alone cannot establish
answer completion. See R68 for the two-slot envelope. R125 passes the approved historical gates. Unconstrained raw formatting remains open.
R118 provides an explicit bare-code output option for raw clients. No change to unconstrained requests.
R113 passes the owner-designated paired quality comparison. R69 passed the mixed-context soak.
R70 scored 15/16 in both modes on the archived C# exact subset.
R79 scored 1/3 on EF in both modes. R80 scored 3/3 on Razor in both modes.
R81 captured all 20 application tasks in both modes. R113 grades the saved pairs.
R82 confirmed two unfinished thinking blocks in the DFlash2 replay.
R85 retained high reasoning for coding after off scored 14/22 versus 19/22.
R87 confirmed three scheduled resumes and corrected two legacy image gate failures in the ledger.
R126 passed the legacy checks on the legacy package and the native registry checks on R61. See the package boundary below.
R101 reproduced 128.74 and 78.02 output TPS on identical application outputs. Startup variability remains open.
R130 improves short synthetic medians against R65 in one launch. Keep the HSA override experimental.
R131 repeated the synthetic rate and matched all 24 mixed responses. R132 rejects promotion after a slow full workload and a reasoning mismatch on request 166.
R133–134 isolated a reproducible concurrent DFlash2 mismatch on coding request 163 at generated index 406. Hold for repair.

### R113 · Owner quality decision

The owner designated the recovered December 42-task C# suite as the
official quality benchmark with no material target-to-speculative
regression. This supersedes earlier workload identification and SDK
blockers. Preserve every other gate. The owner authorized the pinned
image and trusted restore. No application response was regenerated.

[Paired results](../../benchmarks/results/20261218-ie027/draw/owner-quality.json)
show **37/42 direct and 37/42 FP8 DFlash2 width three**. All 42 final
answers and grades agree. This measures one frozen workload, without
claiming identical internal reasoning, general quality or release approval.

| Panel | Direct | DFlash2 | Shared failing indices, zero-based |
| --- | ---: | ---: | --- |
| R70 depth | 15/16 | 15/16 | 12 |
| R81 application | 18/20 | 18/20 | 3, 14 |
| R79 EF | 1/3 | 1/3 | 1, 2 |
| R80 Razor | 3/3 | 3/3 | none |

On ai-deploy in ie027-grade-G6RLKrou, the suite's immutable Docker
index 548d93f8… resolved to Linux amd64 manifest
46a703da08438d0b2cf11a1898ed81b9fc28c83787b25e5220dc47c43bb90aa3
and config 25885524… as recorded in R79. Both dotnet --version and
--list-sdks showed **10.0.301**, despite the suite documentation naming
10.0.111. The standalone 10.0.111 tag lookup returned not found. Use
the suite digest exactly. Do not claim a 10.0.111 execution.

Use R104 inputs, the existing unprivileged account, NVMe temporary
directory and approved Docker access. From the draw directory run
python3 -B grade_application.py SUITE_ROOT DIRECT DRAFT NEW_PRIVATE_DIR.
The preflight requires matching response pairs and all contract hashes.
The original grade_code runs once per identical pair. Only index 19
restores Microsoft.EntityFrameworkCore.Sqlite 10.0.11 from the trusted
workspace before source insertion. All generated code runs offline
in isolated containers. Keep stdout and stderr private. Compare the
[grades](../../benchmarks/results/20261218-ie027/draw/application-grades.jsonl)
excluding timings on rerun. Run python3 owner_quality.py to reproduce
the aggregate from the frozen receipts.

Both length cutoffs yielded CS1519 using the archived extraction.
The [separate R96 controls](../../benchmarks/results/20261218-ie027/draw/application-budget-grades.jsonl)
also failed compilation under the same grader after verifying the
saved answer and source hashes. The 2048 reasoning budget recovered
final text but did not recover task correctness. Keep it out of defaults.

For the opt-in ai-deploy candidate set IE027_RESEARCH_CONTEXT=131072.
Use docker-compose.qwen4.example.yml and docker-compose.qwen4.dflash2.example.yml
from the root followed by these files in upstream/vllm-qwen4-engram,
in order, with the measured host paths and narrow seccomp profile:

```text
compose.ie027.yml
compose.ie027-group4.yml
compose.ie027-grammar.yml
compose.ie027-mixed.yml
compose.ie027-target-draw.yml
compose.ie027-shared-stream.yml
compose.ie027-period.yml
compose.ie027-four-core.yml
compose.ie027-joint.yml
```

The last file pins R61. Omitting it selects R26. Confirm the local image
ID and four distinct cores before use. Run test_ie027_profile.py for a
render-only configuration comparison. Live R68 used the same R61 image
by environment substitution in the scratch compose file. Restore the
preserved experimental service after removing candidate workloads.

### R109 · Operating limits and review decision (quality items superseded by R113)

Keep the R61 image experimental. Use one active request for interactive
coding and at most two for concurrent evaluation. For short structured
answers, request a schema. With raw completions, preserve reasoning
boundaries and treat missing final content as incomplete. The optional
2048 thinking budget recovered two application cutoffs in R96. Its
two recovered responses still failed the original grader in R113. Do not change the default.

[Standard workload](../../benchmarks/results/20261218-ie027/draw/four-standard.json),
24 requests per submission level. TPS includes reasoning. Aggregate
rates include prefill. Peak running and waiting are separate maxima.

| Submitted | Peak running | Peak waiting | Aggregate output TPS | Median per-request decode TPS | TTFT median / p95, seconds |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 0 | 140.50 | 160.62 | 0.17 / 0.19 |
| 2 | 2 | 1 | 157.88 | 97.07 | 0.26 / 2.37 |
| 4 | 2 | 2 | 171.88 | 97.31 | 4.61 / 7.98 |
| 8 | 2 | 6 | 167.29 | 96.32 | 13.39 / 19.11 |

Four submissions increased aggregate output by 8.9% over two and added
4.35 s to median TTFT. Avoid that queue for interactive use. Across
the complete R66 workload, 50677 of 89607 draft tokens were accepted.
Peak sampled card memory was 17.34 and 17.28 GiB. These observations
do not qualify larger cache allocations. R101 measured 78.02–128.74
decode TPS on three matched application prompts. Do not promise the
152.37 weighted standard rate on every restart.

[Long prompt pairs](../../benchmarks/results/20261218-ie027/draw/four-long.json)
used fresh synthetic prompts and 256 output tokens per request.

| Input per request | Pairs | Peak active | Aggregate output TPS | Median TTFT per pair, seconds |
| ---: | ---: | ---: | ---: | ---: |
| 65280 | 1 | 2 | 13.24 | 24.73 |
| 130816 | 3 | 2 | 6.45–6.68 | 52.97–54.08 |

At 131072 total tokens the two output streams overlapped for only
2.52–2.57 s per pair. Budget up to 75.43 s observed TTFT for the
slower request. The [1263 s mixed soak](../../benchmarks/results/20261218-ie027/draw/four-soak.json)
completed 192 requests with no preemptions or memory-limit events.
Its short output windows cannot establish sustained long-answer rates.

[Qwen4 plan](../../benchmarks/results/20261218-ie027/draw/qwen4-review-r109.json)
records 39 passes across 42 entries. Eleven automatic checks ran with
python3 tools/radiance.py qualify qwen4 --run-auto. The newly included
R107 render check ran manually. The receipt distinguishes retained
evidence from fresh results. LFM3, host KV retention and native MTP
were not run in this profile. The separate
[release plan](../../benchmarks/results/20261218-ie027/draw/review-gates.json)
retains its failed and partial checks. Neither count grants acceptance.

**R109 decisions and inputs (first two resolved by R113)**

* Recover the original owner runner, exact invocation, suite revision
  and thresholds. No substitute is authorized. R104 covers only the
  separately archived C# application set.
* Obtain authorization for the pinned SDK and trusted restore before
  grading the saved responses. Preserve both R94 cutoff flags.
* Keep the December 6/12 mismatch and raw 8192 formatting failure
  open. R108 establishes that matching the archive would not by itself
  deliver correct formatting. The stock alternative also missed sampled
  tools. No historical reference change is recommended on this evidence.
* Preserve R87 legacy failures. Native replacements cover different
  validation boundaries. Review release applicability explicitly before
  any promotion. No merge or deployment is authorized here.

### R107 · Reproduce the archived client profile

The [environment example](../../upstream/vllm-qwen4-engram/ie027/ai-deploy.env.example)
sets IE027_SERVED_MODEL_NAME=qwen4-dev for the archived client.
Omit that variable for the original qwen4-amd-mxfp4-smoke profile.
Render from the repository root using Bash. This does not launch anything.

```bash
d=upstream/vllm-qwen4-engram
python3 "$d/test_ie027_profile.py"
files=(docker-compose.qwen4{,.dflash2}.example.yml "$d"/compose.ie027{,-group4,-grammar,-mixed,-target-draw,-shared-stream,-period,-four-core,-joint}.yml)
args=()
for file in "${files[@]}"; do args+=(-f "$file"); done
env -i PATH="$PATH" HOME="$HOME" docker compose -p ie027-review \
  --env-file "$d/ie027/ai-deploy.env.example" "${args[@]}" config --quiet
```

The second profile fingerprint uses the retained R106 Compose render
from ie027-retrieval-m4DCYnXD/first under project name ie027-review.
It removes the temporary container name, orders volumes by target and
normalizes omitted versus explicit false create_host_path. It retains
source paths, read-only flags, service arguments, port and resource limits.
The default fingerprint stays unchanged. Render success does not verify
host assets. Require the existing guarded lease and physical preflight
including renderD128 at 0000:03:00.0 and renderD129 at 0000:06:00.0,
the R61 image ID and the [live seccomp hash](../../benchmarks/results/20261204-qwen4-candidate/engram-seccomp-profile.json)
before any replay. Keep the experimental endpoint restoration plan.

### R111 · Installed image verification and rollback

See R123 below for checkpoint verification independent of image layers.

From the checkout, verify the retained ai-deploy artifacts without a
build, container startup or GPU allocation. Use Python 3.10 or later.

```bash
set -o pipefail
d=upstream/vllm-qwen4-engram/ie027
ssh ai-deploy "sudo -n docker image inspect --format '{{.Id}} {{json .RootFS.Layers}}' 69627fa234b6 e0545b47edc5 5f703a41e230 5f00c2afaadc" |
  python3 "$d/check_image_chain.py"
```

The [manifest](../../upstream/vllm-qwen4-engram/ie027/image-chain.json)
pins the four installed IDs, ordered layer digests and the six build
inputs for the last three stages. The R26 parent has 53 layers. R52,
R56 and R61 each add exactly one. All six checked-in build inputs match
the archived revisions. For a separately authorized rebuild use
mixed_qsa as context, Dockerfile then Dockerfile.norm then Dockerfile.joint,
each with --network none --pull=false and --build-arg BASE set to a
verified local tag for the preceding stage. Keep new tags separate.
Do not assume a rebuild reproduces image identity. This read-only check
passed against the retained images. Missing, extra, reordered, altered
layer and changed installer controls failed. No rebuild was performed.

**Rollback on ai-deploy.** Preserve the existing stopped container
qwen4-engram-io_uring-128k-mtp3-c16 during an experiment. Omitting
the last override selects R26 and is not a rollback. Keep the exclusive
ie-003-experimental.lock through restoration. Stop only the owned
candidate, confirm its workers exited and check the preserved container
image against sha256:d08e2271326f6870d62d304e7eedd63b50bad004494b4473135ef1e1c6f4db1f.
If the driver hangs, halt and request owner recovery without reset or retry.
Otherwise start that same container under the guarded restore handler.
R108 used CONTROL_CONTEXT_LEN=131072 with await-control-smoke.sh
(sha256 2efa8f97b466ec03c76c75be2f0504e680a7e7528c652078a2f0b55d8fd95a9c)
and stream.py (sha256 683aa3c1e0dbbff1d9be33130a85caa4951460eaa348972c2cc20271bf84b9ae)
from the qualification scratch root and ie027-answercontrol-6VHxOHyh
respectively. Confirm health, chat, reasoning, tool and streaming finish,
then verify lease release. Leave production vllm-radiance untouched.

## Historical decision at R44

**Hold for integrated qualification.** The R26 experimental image now
passes the two-prompt natural order comparison and the tool panel after
restart. It has not cleared the full release suite or the owner quality
workload. R35 scored 15/16 on the December C# depth suite in both modes. Confirm the intended suite
and grading contract before treating any task results as acceptance.

* [R25 comparison](../../benchmarks/results/20261218-ie027/matched/verify-draft.json)
  and [R26 comparison](../../benchmarks/results/20261218-ie027/matched/verify-draw.json)
  passed verify_outputs.py for 24/24 requests each against the same R25
  direct arm. The original 9/24 mismatch receipt remains historical evidence.
* [Fresh launch](../../benchmarks/results/20261218-ie027/draw/wire.json)
  ie027-wire-ZCJTEeAK passed tool-schema 30/30, client 40/40, open
  objects 40/40 and all four whitespace cases. Run the R14 sequence
  through open-object on R26. The logger confirmed sampled verification.
* The R26 measured synthetic greedy median was 115.5 TPS for one request
  and 101.5 aggregate for two. R29 reached 151.91 on one launch only.
  R33 matched current short outputs 12/12 and aligned raw outputs.
  Historical 6/12 and plain answer formatting failures remain open.
  R28 passed prefix resume, JSON retrieval and long tools on this image.

R34 measured 112.81 weighted BetterBench decode TPS with the R31 override.
R38 passed the mixed-context soak on a fresh start (192 requests, 1312 s).
Two active slots were observed at every shape. The C16 wave queued work.
R44 found a concurrent answer failure beyond the R41 panel. Hold both
CPU period profiles pending isolation. Only 25 ms was exercised in R44.
For the current profile follow the R25 build section then R26. Earlier
profiles below are comparison points only.

## Historical release decision at R16

Hold. Preserve A12, the historical oracle and the experimental control.
The integrated ledger below describes one earlier session. These are
the dispositions across sessions. R14 below distinguishes the 128K derivative from the earlier 32K reference.

| Requirement | Evidence and decision |
|---|---|
| Original owner workload | Blocked on the original runner, suite revision, invocation and grading thresholds. Do not substitute the MTP prompts. |
| Concurrent and speculative parity | Fail. Nine of 24 differing outputs. Focal C# is stable but the peer is order sensitive. R16 isolated an early score difference at the vocabulary boundary. The owner split failed to repair token parity and is excluded. |
| Tool action | Fail. 29/30 with native and experimental renderers. R15 target-only passed 30/30. All 60 argument checks passed. Sampling causation remains inconclusive. Client and open-object checks passed 40/40 each. |
| Instruction screen | Bare output 3/9 chat and 0/9 raw. Three prompts, not independent suite scores. |
| Structured retrieval | R13 passed registered JSON body and stream through 130,048 input tokens. R12 passed the separate long-tool gate on the grammar derivative. Plain raw failures retained. |
| GDN device resume | Pass on the 6144 profile including native scheduled steps. Host KV is outside this profile. |
| Release and Qwen4 suites | Partial. See installed image contracts and manual entries in both qualification plans. Full standard benchmark, sustained stability and final restart qualification remain open. |
| Speed | The unchanged single-request path reached 155.15 median decode TPS in the rejected split launch. R14 measured 100.70. No repeatable 150–157 TPS claim for the packaged candidate. |

Do not promote rejected alternatives, widen score tolerances or infer
task correctness from identical token sequences. Resolve the two failed
families and recover the original suite before full candidate sweeps.

## Reproduce the earlier group-four profile

**Hold for peer parity and sampled tool failures.** The group-four
[override](../../upstream/vllm-qwen4-engram/compose.ie027-group4.yml)
packages the measured 32K run under the existing guarded experimental
lane. It uses two active sequences, FP8 KV, FP8 DFlash2 width three,
native graphs, disk Engram, and no general weight offload. Medium effort
maps to high and tool validation uses parameter strictness. This is a
configured limit. See the short paired 32K screen below for actual overlap and stalls.
Keep the base profile for comparisons and omit the rejected per-channel
draft, padded capture and global skinny-disable experiments.

Build the group-four image as described below. Use the verified environment
and checkpoint revisions from the reference package, updating QWEN4_IMAGE
to sha256:16c00b7ded72fc8b52bbd1bdb2aa8e002c74df6a5632ad5001792634fea1aa83.
The final file pins that measured image. A rebuild with another ID requires
new provenance. No sed edits or extra runtime mounts are needed.

```bash
p=upstream/vllm-qwen4-engram
python3 "$p/test_ie027_profile.py"
docker compose --env-file "$VERIFIED_ENV" -p ie027-review \
  -f docker-compose.qwen4.example.yml \
  -f docker-compose.qwen4.dflash2.example.yml \
  -f "$p/compose.ie027.yml" -f "$p/compose.ie027-group4.yml" config --quiet
```

The render test uses Compose 5.1.2 and compares the normalized service
against ie027-orderpair-dZ4zVj6p. Project network and container naming
are excluded. Bind sources and seccomp paths use test fixtures. Both
checkpoint mounts must be read-only without automatic directory creation.
Actual PCI identity, checkpoint fingerprints, scoped seccomp contents,
lease and resource checks remain live admission requirements. These
commands do not start a service. Earlier sections below record the
historical progression, including superseded experiments.

## First package

The [R46 inventory](IE026_A08_INTEGRATION.md) still applies to the base.
The added operation is the R52 competitive block selection and traversal
order. The previous observer, indexer mount and position-specific replay
are excluded. The package leaves the switch off by default. Set
`RADIANCE_QWEN4_QSA_ORDER=1` before worker import for the corrected arm.
Only the AMD 2048-token / compression-4 selection path is eligible.
Prefill ranks visible scores with stable ties. Decode retains membership.
Both visit competitive blocks in logical order. No grouped projection
certificate is enabled. Grouped state ownership and projection corrections
remain separate integration questions.

Use a local base tag resolving to
`sha256:ca1a3709ce92bdcd96654d70ba7a197d204872b733614dd8f375d0ce9c489c1e`.
From the repository root with BASE set to that verified tag:

```bash
p=upstream/vllm-qwen4-engram
docker build --network none --build-arg RADIANCE_NUMERICAL_BASE_IMAGE="$BASE" \
  -f "$p/Dockerfile.ie027" -t radiance-local:ie027-order .
docker run --rm --network none -v "$PWD/$p:/case:ro" --entrypoint python3 \
  radiance-local:ie027-order /case/test_qsa_order.py
```

Initial ai-deploy image ID
`sha256:bc04b1d0947b9bb6ef72669a1e45245ae98dc6725fddbe7db446f979a23447da`.
The installer and four CPU fixtures passed against the base. Actual graph
dispatch, correctness and serving performance await live comparison.

## First live DFlash2 comparison

Run `ie027-wire-LOtIHOdk` at 2e5cbb71 on the image above used the
R52 grouped profile without mounted code, 8192 context, two sequences,
4096 prefill budget, 1 GiB KV per rank, TP2, FP8 DFlash2 width three.
[Wire evidence](../../benchmarks/results/20261218-ie027/dflash-first.json)
retains wire hashes, comparison counts and speculation/preemption deltas.
Three independent responses per shape yield nine cross comparisons.
The 2164-token focal request ran alone and alongside a 128-token peer.

| QSA ordering | Solo exact top scores | Grouped exact focal scores | Solo vs grouped exact tokens/text/finish | Solo vs grouped exact top scores |
|---|---:|---:|---:|---:|
| Stock | 0/3 | 0/3 | 9/9 | 0/9 |
| Ordered | 3/3 | 1/3 | 9/9 | 0/9 |

One warmup and one measured 2048-input, 128-output wave per concurrency
gave C1 decode 155.34 vs 105.83 TPS and C2 aggregate including prefill
145.73 vs 114.99 TPS, stock then ordered. Both accepted 96/99 drafts
at C1. C2 reached two active requests. Separate launches and a single
wave per cell leave the timing cause unresolved. The 15506 MB per GPU
reading in each arm is a post-wave snapshot, not a peak. No release claim.

### DFlash2 tool outcomes

Both arms passed 40/40 open-object wire checks (five runs across four
cases, streaming and non-streaming). Both **failed** the sampled 30/30
tool-schema gate with 29 passes. The complete results.jsonl files had
identical SHA-256
`1d3a138d8974ebd9374a4bc4d624b4822b6762cba16cf58dc90b1bc28fd61a46`.
On attempt nine both returned a single assert instead of the requested
click on e12. The failure is action selection with parseable arguments.
The shared failure does not establish whether speculation is involved.
The gate uses the unchanged benchmarks/fixtures/tool-schema-multitool.json
at temperature 1 and top-p 0.95. Preserve the full preceding request order
for replay because this fixture supplies no explicit seed.

### Experimental decode ordering

With ordering enabled, RADIANCE_QWEN4_QSA_FUSED_DECODE=1 selects a
single Triton program per 512-ID decode row. A device-side count check
leaves noncompetitive and padded rows alone. Prefill uses the original
stable ranking. The flag is inactive by default and has no effect with
ordering off. The first paired results above predate this option.

In upstream/vllm-qwen4-engram run
`TRITON_INTERPRET=1 python3 check_qsa_decode.py` in the pinned image
for a CPU check. Without that variable the same command requires an
exclusive hardware lane and checks graph replay against torch.sort
while changing counts and row contents. The interpreter matched at
1, 4 and 8 rows. Hardware correctness and benefit remain untested.

### Stock target-only control

[Target-only results](../../benchmarks/results/20261218-ie027/target-stock.json)
on the first image passed 30/30 sampled tool requests. DFlash2's
29/30 remains a failure. An unseeded comparison cannot isolate the
cause of one different action. The same 1 GiB KV budget produced
2112-token hybrid blocks without speculation versus 2176 with it.
All 27 pairwise cross-mode comparisons of the short generated
sequences matched tokens, text and termination. None matched exact
top scores. Score drift also occurred within target-only repetitions.
C1 decode was 30.06 TPS and C2 aggregate was 52.37 TPS. These are
single warm observations with different effective cache geometry.

### Ordered target-only and speculative comparison

[Ordered target results](../../benchmarks/results/20261218-ie027/target-ordered.json)
use the same target-only launch geometry as the stock target control.
All nine solo comparisons across the two ordered modes matched tokens,
text, finish, selected logprobs and top logprobs. For each of the grouped
focal and peer roles, nine of nine matched tokens, text and finish, and
zero of nine matched scores. The target-only ordered arm itself matched
one of three grouped score pairs per role. The residual variation therefore
does not require speculation. These pairs reuse three observations per arm.

Ordered target-only C1 decode measured 50.26 TPS vs 30.06 stock, while
C2 aggregate measured 52.44 vs 52.37. The direction of the C1 difference
reversed under DFlash2. Do not infer a fixed sorting cost from these launches.
The stock target open-object and client gates timed out after 19/40 and
33/40 successful requests respectively. Both are incomplete. The four
alternating request-local whitespace checks passed.

To compare the optional decode trial, run summarize_wire.py with the
DFlash2 run directory and --target and --decode directories on ai-deploy.
The latter expects fused and reference subdirectories, each with three
measured waves per concurrency. Preserve individual trials and compare
the live wire captures before interpreting throughput.

### Required tool selection

Both target-only arms passed 30/30 with identical results.jsonl SHA-256
`39bdf3bee59749c2dce4fde39600e8e3ee26449acb91e0fb03c2bd29ab23f9a7`.
The ordered DFlash2 and both target requests hashed to
`d8b8f6a470479410d9f34b09a64819d9ccf37acfbb10f8e63acb9074edd417a6`.
The returned reasoning for DFlash2 attempt nine indicated an intentional
assertion, consistent with its parsed action. No evidence supports
rewriting parser output or constraining the allowable tool names.

In image bc04b1d0947b the API carries tool_choice into renderer parameters
(entrypoints/openai/chat_completion/protocol.py:711). The Qwen4 renderer
filters arguments against explicit tokenizer parameters
(renderers/qwen4.py:113–122, SHA-256
`8339cd4926e53da414f9ffa7de714e9d49a2f8c1a80f69003cb3e26d3e4b4081`).
The AMD 3a6923b9 tokenizer has no explicit tool_choice parameter
(tokenization_qwen4.py:302–322). The native encoder describes calling
functions as optional (encoding_qwen4.py:640). Required output grammar
can enforce calling a tool without enforcing the intended action.
This source observation alone does not explain a specific sampled choice.
Preserve the native template and original gate. No prompt edits or seed
selection are included in this result.

An omitted request seed is assigned by the runtime in
v1/worker/gpu/sample/states.py:54–58. The speculative path draws for
acceptance in v1/worker/gpu/spec_decode/rejection_sampler_utils.py:623–624.
Identical requests do not guarantee identical random draws across modes.
Separate sampled task accuracy from deterministic parity.

### Target-only tool and JSON outcomes

[Gate receipts](../../benchmarks/results/20261218-ie027/target-gates.json)
include counts, status and hashes. The ordered arm passed all 40
client-tool requests. Its open-object process exited 124 after 25 of 40
requests passed. Both target controls passed the four alternating
whitespace checks. Neither target control completed the open-object
suite within 140 seconds. Keep that result separate from the two
complete DFlash2 runs. Allow at least 400 seconds for this suite and
360 seconds for the client suite in a dedicated target-only window
if needed. Preserve the original per-request limits and lease bounds.
The target-only wrapper exited zero after control restoration and a
stream with two content chunks and one finish event. Wrapper success
only records safe session completion.

### Decode kernel decision

[Three measured waves per concurrency](../../benchmarks/results/20261218-ie027/decode-pair.json)
on 0d3133c, image
`sha256:ad72d5ba9606d4d630059afbae0de32cc08a2e35d3aaa720e429c11d881aacb5`.
Keep the torch ordering reference. The opt-in Triton path matched
graph replay on each GPU at 1/4/8 rows and all 12 greedy outputs
against the same-image reference. Only 6/12 matched the older
target archive. Short C# and compact JSON differed and both reached
the generation limit in this run. The archive is a historical comparator.

| Implementation | Median C1 decode TPS | Median C2 aggregate TPS |
|---|---:|---:|
| Fused | 102.43 | 146.08 |
| Torch reference | 154.07 | 164.40 |

Each arm ran in one process launch, fused first. The earlier ordered
arm reached only 105.83 C1. Launch variability remains a confound,
and the fused candidate has no demonstrated speed benefit. GPU metrics
include the entire wave window sampled roughly every 250 ms.

### Reproduce the experimental reference configuration

[IE-027 override](../../upstream/vllm-qwen4-engram/compose.ie027.yml)
pins the measured local image. This is a guarded research profile,
not a production default. Set QWEN4_IMAGE to the override digest for
base interpolation. Point QWEN4_MODEL_DIR at the verified stock AMD
Quark MXFP4 checkpoint (3a6923b99623cdad0d42ad68935a7fbc7d85cce5)
and QWEN4_DFLASH2_DRAFT_DIR at the RadixArk draft
(cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7). Set QWEN4_RENDER0 and
QWEN4_RENDER1 from the live PCI mappings for 03:00.0 and 06:00.0,
QWEN4_SECCOMP_PROFILE to the scoped io_uring profile, and
QWEN4_ENGRAM_CONFIG to the JSON from the override for base interpolation.

```bash
docker compose --env-file "$VERIFIED_ENV" -p ie027-review \
  -f docker-compose.qwen4.example.yml \
  -f docker-compose.qwen4.dflash2.example.yml \
  -f upstream/vllm-qwen4-engram/compose.ie027.yml config --quiet
```

Rendering on ai-deploy matched the measured reference service command,
environment, image, limits, device mapping, security profile and mount
sources, destinations and access modes. The example uses project-local
network and container naming and prevents creation of a missing draft
directory. The measured run reused an external experiment network.

The reference and fused launch each passed 40/40 client-tool checks
but failed the unchanged sampled gate at 28/30, identical results SHA-256
`fbeee47b8ad9000974815353c6da24c4e6e4fd4a37337e6232dc15ce5fb9a11f`.
Attempt 3 selected assert. Attempt 26 clicked e12 but emitted reason
instead of reasoning. Parameter strictness is a separate experiment.

### Native tool parameter validation

[Parameter run](../../benchmarks/results/20261218-ie027/parameter.json)
used the same reference image and request order as the decode comparison
with only `--tool-strict-level=parameter` added to serving. Both sampled
request files hashed to
`d8b8f6a470479410d9f34b09a64819d9ccf37acfbb10f8e63acb9074edd417a6`.
The unchanged sampled gate **failed 29/30**. Attempt 26 now supplied
reasoning and clicked e12. Attempt 3 again asserted the current state
before clicking. Schema validation alone cannot enforce action choice.
No seed was set, so this single comparison cannot estimate a pass rate.

Client tools and open objects each passed 40/40. Whitespace passed 4/4.
Greedy output matched the ordered reference 12/12. Grouped focal and peer
tokens, text and finish matched all nine cross-pairs each, but only three
pairs each matched selected logprobs exactly. C1 median decode was 106.92
TPS and C2 median aggregate was 147.41 TPS across three 2048+128 waves.
C2 first measured median TTFT was 2.745 s versus 0.479 and 0.483 s.
These waves used completions without tools. Launch variance prevents
attributing the speed change to parameter validation. Keep it experimental.

### Multi-block device prefix resume

Run `ie027-resume-RaMcXQlo` used the ordered reference without the
parameter experiment. Set QWEN4_CONTEXT=16384, QWEN4_PREFILL_BUDGET=6144
and QWEN4_KV_CACHE_BYTES=1073741824 in the verified environment.
The engine logged a 2176-token least common multiple. Keep iteration
histogram boundaries at 4351 and 6144. With the server idle, run

```bash
python3 benchmarks/bin/check_gdn_prefix_resume_live.py \
  --base-url http://127.0.0.1:18746/v1 --model qwen4-amd-mxfp4-smoke \
  --cache-block-tokens 2176 --prefill-budget 6144 \
  --output "$RUN_ROOT/gdn-prefix-resume.json"
```

[All three cases](../../benchmarks/results/20261218-ie027/gdn-prefix-resume.json)
reused 4352 tokens of 8715 after a 4353-token primer and completed
the suffix with one matching histogram observation. All 32 output IDs, text and length
termination matched each cold control. This does not qualify host KV
restoration, concurrent resume or full 16K capacity.

### Medium effort mapped to native high

Opt-in research profile only. The pinned tokenizer has no native medium
level. Keep explicit low, high, xhigh and off mappings unchanged. This
changes the effective reasoning budget for **all** medium requests.
Generate the experimental override in a new scratch directory and use
it in place of compose.ie027.yml in the render command above:

```bash
sed -e 's/"medium":"low"/"medium":"high"/' \
    -e '/^      - --tool-call-parser=qwen4$/a\      - --tool-strict-level=parameter' \
    upstream/vllm-qwen4-engram/compose.ie027.yml > "$RUN_ROOT/effort.yml"
```

The rendered command matched ai-deploy run ie027-effort-kxgCLFdX.
Only the medium mapping changed relative to the parameter run. The same
sampled request SHA-256 passed 30/30. Average completion length increased
from 90.9 to 113.9 tokens, maxima 137 and 151 respectively. This single
unseeded success is evidence for a candidate, not a reliability estimate.
The native level change is a deployment choice and is not enabled by default.

[Run receipts](../../benchmarks/results/20261218-ie027/effort.json)
show 40/40 client and 40/40 open-object passes and 12/12 greedy matches
against ordered. Solo and grouped tokens matched, but grouped selected
scores did not match exactly. C1 median decode was 100.64 TPS with
339 ms median TTFT. C2 aggregate median was 149.31 TPS. These are
completion waves without chat rendering. The C1 gap to the 154.07 TPS
reference launch needs a matched dispatch and telemetry comparison.

### CPU placement crossover

[24 measured waves](../../benchmarks/results/20261218-ie027/placement.json)
on the high-effort profile, one resident launch, constant Docker quota
400000 us per 100000 us period. Change only the experimental container's
allowed logical CPUs between phases. Wide means 0-11 on the Ryzen 9600X.
Narrow means 1-4, four distinct physical cores. Do not copy the IDs to
another machine without checking sibling topology.

| Phase | C1 decode TPS | C2 aggregate TPS | C1 throttled periods | C2 throttled periods |
|---|---:|---:|---:|---:|
| Wide | 110.90 | 110.12 | 16 | 24 |
| Narrow | 117.22 | 133.07 | 2 | 2 |
| Narrow repeat | 119.50 | 136.08 | 3 | 2 |
| Wide restored | 105.89 | 113.15 | 16 | 23 |

Each cell is a median of three after one warmup. Run C1 then C2 per
phase with run_serving_capacity.py, 2048 input, 128 output, fresh salts.
Save each wave under parameter/ as PHASE-C-TRIAL.json (wide, narrow,
narrow2, wide2, numeric C, measured/second/third). Sample cpu.stat and
io.stat before and after as PHASE-C-TRIAL-{before,after}.{cpu,io} with
the same timing markers and telemetry as summarize_wire.py. Run
summarize_placement.py with the session root. Counters cover the whole
client invocation. Throttled microseconds are accumulated across CPUs,
not elapsed stall time. Read bytes are cgroup totals, not Engram attribution.

C1 acceptance stayed 96/99. C2 reached two active requests in every
wave, accepting 192/195 or 192/198. No preemptions. After restoring
wide placement, 12/12 greedy outputs matched the prior high-effort run.
This does not establish parity under narrow placement. The reversal
supports placement as a contributor to this launch's throughput. It
does not explain the full 154 TPS launch or establish a new default.

### Historical and same-image target controls

[Strict comparison](../../benchmarks/results/20261218-ie027/greedy.json)
uses array order historical target, current target, current DFlash2.
The archived target SHA-256 matches the Dec 5 capture in
qwen4-phase2-9hTy70hW/amd-mxfp4-dflash-precision-3zl7jTVP/tp2-direct/parity.jsonl.
Same AMD checkpoint, eager image
`sha256:cf476bed24357598ee2396811dfe8029053cab49c12b074b07eae082b073f0e8`,
2048 prefill budget. The older capture utility added request IDs.
All tokenized prompts match. Temperature zero, seed 20260823, five
logprobs, 96 output limit, three trials per prompt in both versions.

Run ie027-greedy-RvIUCpvI used the high-effort command with only
--speculative-config removed. Against ie027-effort-kxgCLFdX the registry
check_qwen4_mtp_parity.py compare command passed 12/12 on prompt IDs,
output IDs, text and finish. Effective hybrid blocks were 2112 vs 2176.
Both current modes still failed historical equivalence 6/12. Short C#
first changed at zero-based position 0, compact JSON at 16, across
all trials. Both prompts hit length in all three modes. Their raw outputs
do not establish task quality. The archive difference exists without
DFlash2. No historical reference or threshold has been replaced.

[Same-image eager control](../../benchmarks/results/20261218-ie027/eager-check.json)
ie027-eager-p3787KAc replaced compilation and graph metrics with
--enforce-eager on the current target-only command. Witness SHA-256
`56afc36a836a30e306a380e06622392a93b173fdf731c9361e788df0c3882b4c`.
All 12 outputs matched the current graph target. The same six differed
from the archive. Both eager logs report 40 RadianceQuarkW4A16Experts
layers and 2112-token hybrid blocks. This rules out graph replay as a
necessary cause on these prompts. The image and prefill budget still
differ from the archive. Chat effort and tool flags are outside these
raw completions. Keep the historical failure visible when evaluating
task quality and any proposed reference decision.

### Extended context screen

Use the high-effort override with QWEN4_CONTEXT=32768,
QWEN4_KV_CACHE_BYTES=2684354560 per GPU and QWEN4_PREFILL_BUDGET=6144.
The rendered command matched ie027-context-XNQrSS4H. The model, chat,
reasoning, tool and streaming smoke and all three 2176-block GDN resume
cases passed in this launch.

[Retrieval](../../benchmarks/results/20261218-ie027/context-retrieval.json)
used run_qwen4_retrieval_gate.py --length 8192 32512 with and without
--stream. All four pairs returned identical IDs. JSON passed 4/4.
At 8192 both plain replies embedded the correct code in a sentence,
failing the first-line gate. At 32512 both passed the first-line check
but continued past the requested code. All four plain responses stopped
at length. Do not count them as exact answers.

[Two-request capacity](../../benchmarks/results/20261218-ie027/context-capacity.json)
used run_serving_capacity.py --output-tokens 128 --concurrency 2 with
fresh salts. Each single wave reached two active requests, peaked at one
waiting and completed both without preemption. No sustained capacity
claim. Aggregate TPS includes prefill.

| Input each | Median TTFT s | Median per-request decode TPS | Aggregate TPS |
|---|---:|---:|---:|
| 8192 | 3.87 | 66.12 | 34.96 |
| 16384 | 7.45 | 71.99 | 25.23 |

### Natural concurrent regression

[Strict natural comparisons](../../benchmarks/results/20261218-ie027/natural.json)
use capture_grouped_mixed.py from benchmarks/results/20261208-ie-026
without --long. Capture solo with --solo and grouped without it in
parameter/{solo,grouped}/{0,1,2}.json. Run summarize_natural.py with the
target and candidate run roots in that order. Temperature zero, seed
20260823, cold salts, 128 generated tokens. All reached length. This
tests repeatability of raw completions, not the usefulness of a chat reply.
The paired requests start at a barrier. Their exact engine step boundaries
are not instrumented. Pairwise counts reuse three observations per mode.

Target-only ie027-natural-bhcCKZRF removed the speculative config from
the extended profile. Effective cache blocks were 2112 vs 2176. All
nine solo cross-pairs matched. Target C# solo versus grouped matched
9/9. DFlash2 C# solo versus grouped matched 0/9. The latter first
changed at index 42 from ID 523 (class) to 1654 (method), with a solo
tie and grouped margin 0.25. The grouped peer varied within each mode,
matching just 1/3 repeat pairs per mode. Do not promote on the basis
of the 12 short greedy passes. Preserve both failure classes.

[Target retrieval](../../benchmarks/results/20261218-ie027/natural-target-retrieval.json)
used identical input token hashes. Both JSON results matched DFlash2
exactly. Target plain output was exact at 8192 but repeated the code
with punctuation at 32512, failing that first-line gate. The first
target vs DFlash2 plain token changes were at indices 0 and 9 respectively.
Neither configuration passed the complete retrieval gate.

### Four-row RDNA4 dispatch experiment

Both controls reuse the extended context high-effort session configuration
and the natural capture panel. The short greedy comparator is the current
8K target run, so context and cache geometry differ. All measured speed
waves were C1 2048+128, three after one warmup, separate process launches.

* [Skinny disabled](../../benchmarks/results/20261218-ie027/skinny.json)
  via VLLM_ROCM_USE_SKINNY_GEMM=0, ie027-skinny-GqZwIlne. Reject.
  Peer repeat pairs passed 3/3, but focal solo vs grouped remained 0/9,
  first changing at 36. Current short matches fell to 6/12. C1 median
  124.62 TPS cannot justify this regression.
* [Group four](../../benchmarks/results/20261218-ie027/group4.json),
  ie027-group4-1RCSdrE2. Focal solo vs grouped improved to 9/9 and each
  mode matched its current natural target 9/9. Current short 12/12,
  historical 6/12. Peer repeat pairs remained 1/3, first change at 12,
  with 0/9 against the natural target. C1 median 103.31 TPS. This single
  screen does not qualify the new route or establish a C2 cost.

Build in upstream/vllm-qwen4-engram with radiance-local:ie027-0d3133c
resolving to the ad72d5ba digest above. Use docker build --network none
--pull=false -f Dockerfile.ie027-group4 . and run test_group4.py with
install_group4.py mounted alongside it in the image for CPU checks.
Measured image sha256:16c00b7ded72fc8b52bbd1bdb2aa8e002c74df6a5632ad5001792634fea1aa83.
Only this experimental image with RADIANCE_RDNA4_BF16_GROUP4=1 delegates
eligible eight-row BF16 operations to two native four-row operations.
The source pin, RDNA4 skinny eligibility, contiguous input, absent bias,
output size and weight cap all apply. No request metadata or stored results
are used. Two CPU tests passed. FULL graphs ran at four and eight rows,
and the container flag was verified. Kernel counts and per-descriptor
numerical fidelity have not been measured. Keep disabled by default.

### Peer and draft isolation

[Ordered pair results](../../benchmarks/results/20261218-ie027/order.json)
repeat the 32K group-four profile on FP8 (ie027-orderpair-dZ4zVj6p)
and remove only the draft quantization key for the BF16 control
(ie027-draftbf-ntbvrgQD). Both retained width three, Triton attention,
2176-token blocks and FP8 device KV. Startup lists 31 ROCmFP8ScaledMM
draft linears versus 34 unquantized BF16 linears. No new weights.

For disposable staging only, apply ordered-pair.patch from the receipt
directory to the archived capture_grouped_mixed.py using git apply
in a clean copy. Leave the archived client unchanged for hash-bound
historical tools. Capture three cold runs per mode into parameter/MODE
as 0.json through 2.json. Modes in order are solo (--solo), grouped
(two independent requests), peeronly (--peer-solo), first
(--paired-order peer), second (--paired-order focal). The last two
submit a list in one request and verify returned indices and input
tokens against solo. API input order does not establish physical slot
assignment. Run summarize_order.py FP8_ROOT BF16_ROOT after recording
one warm and three measured 2048+128 C2 waves per arm in parameter
as c2-{warm,measured,second,third}.json.

For each precision the focal C# output matched solo 9/9 in each pairing.
The scheduler peer repeated 3/3 alone and matched 9/9 across precisions
alone, but each pairing scored 0/9 against its own solo. Peer second
repeated 3/3 per mode and matched across precisions, with first change
from solo at index 16. Independent concurrent peers repeated only 1/3
on each arm. The BF16 result excludes FP8 draft activation scaling as
a necessary cause here. It does not certify the FP8 draft independently.
C2 aggregate medians were 133.41 TPS FP8 and 100.83 BF16, separate
launches. Retain FP8 for the campaign. This is a failed parity gate.

### Same-image direct control for paired requests

[Strict order gate](../../benchmarks/results/20261218-ie027/direct-order.json)
failed on the width-three FP8 candidate. Use check_order.py TARGET_ROOT
CANDIDATE_ROOT in benchmarks/results/20261218-ie027 with the ordered
capture layout above. Exit 1 retains all differences. Run test_order.py
for synthetic repeated-but-wrong peer and swapped-prompt controls.

Target ie027-directpair-cdzjAm8N removed only speculative configuration
from ie027-orderpair-dZ4zVj6p. Cache LCM changed from 2176 to 2112.
Solo peer matched across modes 9/9. With the peer second in the same
API request, target matched its solo 9/9, DFlash2 candidate 0/9. The two
paired arms each repeated exactly but differed at zero-based index 16
in all nine cross-pairs. With peer first, target itself matched its
solo only 3/9. Both arms exhibited a change at index 12. Focal C#
matched throughout. The issue is order-sensitive at the API boundary.
No physical row assignment or first faulty kernel is inferred from it.

### Reject uniform eight-row capture

[Padding control](../../benchmarks/results/20261218-ie027/pad8.json)
ie027-pad8-BjiafHbi changed only cudagraph_capture_sizes to [8] in
the FP8 four-row profile. FULL logs show four actual plus four padding
rows and eight actual plus zero padding. The order gate against
ie027-directpair-cdzjAm8N failed. Peer second matched the candidate's
own solo 9/9 but the candidate solo changed at zero-based index 16
against the target solo in every pair. Peer first still scored 0/9
against candidate solo. Focal C# stayed exact. Current target short
greedy matches fell to 6/12. C2 median aggregate was 101.03 TPS.
Keep [1,2,4,8]. These observations implicate physical graph geometry
without identifying a specific operator or proving a cache defect.

### Integrated gate ledger at 32K

[Receipts](../../benchmarks/results/20261218-ie027/integrated.json)
for ie027-integrated-tQ7crWft on the four-row image with FP8 draft,
high-effort mapping, parameter validation and normal [1,2,4,8] capture.
Release decision remains **hold**. Order after startup was smoke, whitespace,
sampled tool, client, open objects, buffered and streamed retrieval, GDN.
The earlier 30/30 was on a different image and request sequence.

| Check | Status | Evidence |
|---|---|---|
| Chat, reasoning, tool, streaming | Pass | All five stages including model identity |
| xgrammar-request-whitespace-live | Pass | 4/4 |
| tool-schema-live | Fail | 29/30, attempt 2 chose keypress rather than click |
| client-tool-live | Pass | 40/40 |
| open-object-tool-live | Pass | 40/40 |
| gdn-prefix-resume-live | Script passed, step geometry unverified | 3/3, each reused 4352 tokens |
| Retrieval | Fail | Both 8192 plain first lines failed. JSON 4/4. Neither plain length returned only the code. |
| correctness-equivalence | Fail | Same-image saved direct and FP8 order sessions, nine differing requests of 24 |
| Original owner harness | Unconfirmed | Original C# token IDs retained. Complete owner suite, invocation and threshold file have not been located. |
| betterbench-standard, full capacity and sustained stability | Not run on this image | Scoped waves cannot substitute for final qualification |

For the equivalence check, run export_order.py ROOT OUTPUT for each
of ie027-directpair-cdzjAm8N and ie027-orderpair-dZ4zVj6p in separate
empty destinations. The adapter pins the short natural capture client
to recover its temperature and seed. Run benchmarks/bin/verify_outputs.py
on the two destinations. This preserves every observed prompt ID, text
and length. All 15 case files were present. See direct-order.json for
the separate token and finish comparison. These controls use the same
image and profile but were captured in earlier sessions.

### Task-shaped streaming screen

[Single observations](../../benchmarks/results/20261218-ie027/tasks.json)
from ie027-tasks-pjbcXXUm, same group-four profile as the integrated gates.
BetterBench 575cc3925bac922d6ad4a39e62502673799979d9, raw results SHA-256
17f4b68d6b1cd8edff63ee959abe81a14d514f4e7544cab7bf044b44e96d7f2b.
With that checkout on PYTHONPATH and a fresh receipt directory, run

```bash
python benchmarks/bin/run_betterbench_receipted.py "$RUN_ROOT/receipts" run \
  --endpoint http://127.0.0.1:18746/v1 --model qwen4-amd-mxfp4-smoke \
  --categories code file_edit json reasoning --passes 1 --warmup 1 \
  --no-concurrency --no-prefill --max-model-len 32768 --no-html \
  --out "$RUN_ROOT/tasks.json"
```

Decode TPS was 79.9 code, 68.1 file editing, 74.8 JSON and 66.3 reasoning.
TTFT ranged from 132.5 to 165.6 ms. Session counters including smoke and
warmups reported 2526 accepted of 3873 proposed tokens (1036/827/663
by position across 1291 proposals). No paired speed claim, task grading
or standard qualification. Keep separate from token-ID throughput.

All four samples flagged chunk/token count mismatch. BetterBench client.py
uses (completion_tokens - 1) / decode_wall for decode TPS. Chunk timing
cannot establish per-token latency here. Code and reasoning hit 600 tokens,
file editing hit 500, and JSON stopped at 98. Only transport success was
measured. The original endpoint restored with exit 0, HTTP 200 and one
stream finish event. The experimental lock was independently reacquired.

### Native chat retrieval versus raw completion

[Chat receipts](../../benchmarks/results/20261218-ie027/chat-retrieval.json)
from ie027-chat-EgVI0gNj at e44cebf on the integrated group-four profile.
Use the same retrieval command with --chat --length 8192 32512 once
buffered and once with --stream. The client detokenizes the original
IDs into a single user message, requests thinking off and checks text
round-trip. No code-specific stop strings or answer hints were added.

All eight calls returned the exact plain code or the correct JSON object
and stopped. Streaming and buffered token IDs matched for every pair.
The 8192-token raw prompts retained exact user IDs and became 8215 tokens
with chat formatting. At 32512, JSON retained user IDs (32535 rendered).
Plain retokenized differently (32534 rendered), limiting that comparison
to identical text. Chat formatting is a practical route for these requests.
This does not repair raw completion or isolate a particular kernel.
The registered raw JSON gates still require longer lengths for full coverage.

### Draft per-token activation control

[Order gate and waves](../../benchmarks/results/20261218-ie027/ptpc.json)
for ie027-ptpc-VadUoEkJ. Repeat ie027-orderpair-dZ4zVj6p with only the
draft speculative-config quantization changed from fp8 to fp8_per_channel.
Use check_order.py with ie027-directpair-cdzjAm8N first and this run
second. Runtime 937ab3837 selects dynamic per-token activations and
per-output-channel weight scales in model_executor/layers/quantization/online/fp8.py.
Startup recorded RowWiseTorchFP8ScaledMMLinearKernel on 31 draft linears.
Three stayed BF16. This changes weight scaling and dispatch as well as
activation scaling. It addresses the batch-wide mechanism in the
[coefficient replay](IE026_A08_INTEGRATION.md) without isolating its effect.

Exit 1. Each C# cross-mode comparison passed 9/9. The peer matched
target solo 9/9, yet both fixed orders matched target 0/9 and its own
solo 0/9, first differing against its solo at indices 12 and 16.
The three freely grouped peer runs agreed in only one of three pairings.
Keep the existing draft. No new scheduler investigation is implied.

After warmup, median aggregate C2 output was 101.24 vs 133.41 TPS
at 2048+128 with two active requests. Accepted/proposed tokens summed
to 576/585 vs 576/594. Separate launches and cache salts limit timing
attribution. Higher observed acceptance did not translate into faster
completion. This does not establish a general per-token kernel penalty.

### Required-tool renderer experiment rejected

[Paired gate records](../../benchmarks/results/20261218-ie027/required.json)
compare ie027-integrated-tQ7crWft and ie027-required-KaO7xELW. In
[archived experiment](../../benchmarks/results/20261218-ie027/rejected-required/)
run python3 test_required.py and build with Dockerfile.ie027-required,
network none and BASE set to the verified group-four tag. The experimental
image sha256:b3191de4b02e191e42b4989853a460d871bac0b4b3e88628c6f121a33397f9ec
added RADIANCE_QWEN4_REQUIRED=1 at launch. Run the integrated sequence
through open-object, stopping before retrieval. Both CPU tests passed.

This conveyed the API requirement as a system message through the native
encoder only for required choice with tools and no explicit tokenizer
support. The request hash was unchanged. Prompt length rose from 484
to 503. The sampled gate remained 29/30. Attempt two changed from
keypress to assert, with 659 completion tokens on the experiment.
Mean completion length rose from 113.37 to 138.60. Both arms passed
40/40 client, 40/40 open objects and four whitespace cases. These are
unseeded observations. They do not establish an error probability.
Keep the native renderer. Neither schema enforcement nor an explicit
call requirement guarantees selection of the intended action.

### Full 32K budget with two active requests

[Wave receipts](../../benchmarks/results/20261218-ie027/boundary.json)
from ie027-boundary-iJaO5LWm using the measured group-four profile.
After smoke, run gate/run_serving_capacity.py with --input-tokens 32512
--output-tokens 256 --concurrency 1 then 2 three times, --model
qwen4-amd-mxfp4-smoke and unique --salt and --output per wave. Synthetic
C# declarations, greedy, ignore EOS. All seven finished at length. No
prefix hits or preemptions. Samples reached two running and one waiting
at different times in every paired wave. Decode intervals overlapped.
Aggregate output includes prefill. Decode columns follow first-token order.

| Wave | TTFT seconds | Request decode TPS | Aggregate TPS | Longest chunk gap seconds |
|---|---|---|---:|---:|
| Solo | 12.08 | 93.80 | 17.30 | 0.071 |
| Pair 1 | 9.68 / 22.76 | 16.69 / 106.26 | 20.35 | 5.446 |
| Pair 2 | 7.55 / 14.55 | 27.72 / 107.15 | 30.24 | 1.001 |
| Pair 3 | 7.52 / 14.52 | 28.04 / 97.61 | 29.88 | 1.001 |

The slower stream followed arrival order even when request IDs reversed.
The gap coincided with peer prefill. No kernel cause is established.
Paired acceptance was 1106/1272. Each GPU peaked near 19.29 GiB in
one-second sysfs samples during the paired waves. Shorter spikes may
be missed. All output hashes coincided despite two distinct prompt hashes.
This is capacity evidence only, with no independent task-quality score,
sustained-load qualification or evidence above two active requests.

For summarize_boundary.py ROOT use parameter/{1-solo,2-first,2-second,2-third}.json,
session-timing.tsv with uptime seconds and NAME-start/NAME-end around each
wave, and boundary-vram.tsv containing uptime seconds and mem_info_vram_used
bytes for PCI 03:00.0 and 06:00.0 in that order. Original endpoint restored
with exit 0, HTTP 200, one streaming finish and lease verified free.

### Prefill budget comparison and GDN evidence correction

[4608 screen](../../benchmarks/results/20261218-ie027/budget.json)
ie027-budget-5jkqBKDK repeated the boundary sequence with only the
prefill budget and corresponding upper iteration histogram bucket
changed from 6144 to 4608. Same group-four image and synthetic prompts.
All seven calls completed without preemptions. Solo decode 148.26 TPS
versus 93.80 in the other launch is a single observation per configuration.
Warmed paired aggregate was 28.60 and 28.61 TPS versus 30.24 and 29.88.
Worst first-pair chunk gap was 5.482 vs 5.446 s. Both warm pairs in both
launches still reached 1.001 s gaps. Both server logs recorded first-pair
JIT for state gather/scatter, top-k, PLE convolution and checkpoint storage.
This is temporal association only. Keep 6144. Restoration exited 0,
HTTP 200, stream finished, lock free.

[Resume receipts](../../benchmarks/results/20261218-ie027/budget-gdn.json)
used --cache-block-tokens 2176 --prefill-budget 4608 after these waves.
The script passed 3/3 including exact cold/resumed outputs and 4352
cached tokens. **Single-step execution is unverified for both profiles.**
At 6144 the seven 32512-token requests produced seven observations
above 6144. At 4608 the same requests plus three cold 8715-token GDN
requests produced ten above 4608. Thus a large observation need not
represent one scheduler step. See pinned vLLM 937ab3837,
vllm/v1/core/sched/scheduler.py:2635, metrics/stats.py:348-349,481,547
and metrics/loggers.py:1287. Output accounting adds the computed prompt
total to generation tokens. The same histogram cannot distinguish a
split suffix from one dispatch. Preserve the original thresholds and
receipts. Require actual scheduled-token evidence before claiming the
multi-block step. No evidence here establishes a state corruption.

### GDN scheduled-step confirmation on the 6144 candidate

Run ie027-steps-n3iQNcjV closes the R09 geometry gap for the group-four
6144 profile only. Enable native --enable-logging-iteration-details for
this isolated qualification window. After smoke, record a Docker log start
timestamp, run gdn-prefix-resume-live alone at block 2176 and budget 6144,
and collect docker logs --since that timestamp before any other requests.
Use one API server. Save the isolated iteration lines as gdn-iterations.log
and run gdn-prefix-resume-scheduled-steps. No serving patch or replay data
is required. Leave detailed logging disabled in the normal profile.

Each cold prompt scheduled 4352 then 4363 tokens. Each primer scheduled
4353. Each resumed request reused 4352 and scheduled its entire 4363-token
suffix at iteration 83, 105 or 127 respectively. All three original checks
passed, including exact IDs, text and finish. The extra check rejects
splits, missing iteration indices, concurrent requests and excess context.
This confirms device resume in serial operation only. The 4608 experiment
and historical histogram-only runs remain independently unconfirmed.
The endpoint restored with status 0, HTTP 200, one streaming finish and
the lease free.

Replay the sanitized records with

```bash
d=benchmarks/results/20261218-ie027
python3 benchmarks/bin/check_gdn_prefix_resume_live_steps.py \
  "$d/gdn-steps.json" "$d/gdn-iterations.log.txt" | diff - "$d/gdn-verified.json"
```

### Installed image checks on group-four

[Input and log hashes](../../benchmarks/results/20261218-ie027/image-contracts.json)
for ie027-image-rHiawOYD. CPU only, offline, no GPU devices or model
generation. On the exact 16c00b7ded72 image run the registry commands
for xgrammar-spec-image, qwen4-chat-stream-tool-finish-image (7 cases),
raw-completion-structured-reasoning-image, qwen4-empty-tool-envelope-image
(12 cases with the read-only AMD tokenizer) and qwen4-native-int64-image.
All five exited zero with RADIANCE_QWEN_INT64_BOUND_COMPAT=1, two CPUs
and a 6 GiB memory limit, no swap allowance.

For qwen4-engram-reader-image use the same test_ple_disk_reader.py
as qwen4-final-image-reader-kv-GZszxpkU, SHA-256
700ca71f3189f36dbca2b164d24438e374b2fd498015072758c1ec60b392f62c.
Run the backend assertion and isolated pytest with --noconftest and a
writable NVMe basetemp. Each invocation used 0.5 CPU, 1500 MiB and no
swap allowance. Default container security reported pread, 26 passed.
The scoped Engram seccomp profile reported io_uring, 26 passed. This
does not establish GPU staging parity or sampled tool selection. Service
remained online and returned HTTP 200. The lease was independently free.

### Instruction accuracy is separate from parity

The source of original_csharp in the maintained gate is commit
05a13418183cfa50eeb3c810b1af40642a45d5e8. It preserves one 11-token
witness. The gate also contains three string prompts. It does not specify
the owner's full task set, grading invocation or acceptance thresholds.
The separate CsharpDataBuilder benchmark records inspected were Qwen3.8
runs. No private suite content is included here.

[Diagnostic scores](../../benchmarks/results/20261218-ie027/instructions.json)
in order: ie027-greedy-RvIUCpvI (8K target-only), ie027-group4-1RCSdrE2
(32K DFlash2 raw), ie027-instruct-01dQ5nef (same group-four profile, chat).
Each used check_qwen4_mtp_parity.py SHA-256
5a0198fb1cafa665843a820304716f9b387d39b2b7075fcdd2fbc54230c1233f.
Use PYTHONPATH=benchmarks/bin with instructions.py PATH for an existing
witness JSONL, or append --capture-model qwen4-amd-mxfp4-smoke with a fresh
PATH on the guarded local endpoint. The latter sends the three literal
instructions as user messages, thinking disabled, no schema, greedy seed
20260823 and 96 output tokens. No score is assigned to the token-only case.

Both raw arms scored 0/9 despite matching each other. They produced
explanations instead of a declaration or JSON, and multiple-choice text
for arithmetic. Chat scored 3/9. All arithmetic replies were 41. All
C# and JSON replies contained the requested declaration and compact object
inside Markdown fences, failing bare-output checks. Every case repeated
identically within its arm. These are three prompts repeated three times,
not nine independent tasks. The declaration matcher checks the direct
positional record form only. Do not rewrite responses or apply this
diagnostic as a substitute for owner grading. The original endpoint
restored with exit 0, HTTP 200, one streaming finish and the lease free.

## R11 native grammar packaging

The group-four image passed six additional installed checks. Two legacy
contracts failed. The open-object test imports a private normalizer absent
from the native registry. Its native variant checks ten accepted and rejected
wire forms via the public matcher. The legacy grammar test expects early
Int64 rejection. Native rejection occurs during XGrammar validation.
Testing that boundary exposed a separate runtime bug. The native installer
skipped the existing sampling guard and let invalid modern tags reach
Guidance, which only accepts the legacy format. The native installer now
applies the same guard. The derivative image passed the three native
contracts offline. This does not address wrong action selection or peer
ordering. No live results transfer to the derivative.

From repository root with the exact local base in native-grammar.json,
build with the following command and run the three recorded commands in
the resulting image with the checkout mounted read-only as working directory.

```sh
docker build --network none --pull=false --build-arg BASE=radiance-local:ie027-group4-okdhilex \
  -f upstream/vllm-qwen4-engram/Dockerfile.ie027-grammar -t ie027-grammar .
```

## R12 long-context tool gate

[All 12 requests](../../benchmarks/results/20261218-ie027/long-tool.jsonl)
passed qwen4-long-context-tool-live on the R11 derivative. Auto and strict
tools returned the expected arguments and finish reason in both body and
stream modes. Strict streaming passed three times at each length. Actual
prompts were 64,511–64,516 and 122,872–122,877 tokens. Each request reserved
6,144 output tokens. Repeated prompts can reuse cache. Elapsed times include
prefill, so these are neither decode rates nor matched latency comparisons.

Only the image and context changed from the 32K integrated environment.
Use the R11 image ID in the verified environment and render as follows.
Use the existing guarded lane only for physical execution.

```bash
p=upstream/vllm-qwen4-engram
IE027_RESEARCH_CONTEXT=131072 docker compose --env-file "$VERIFIED_ENV" -p ie027-review \
  -f docker-compose.qwen4.example.yml -f docker-compose.qwen4.dflash2.example.yml \
  -f "$p/compose.ie027.yml" -f "$p/compose.ie027-group4.yml" \
  -f "$p/compose.ie027-grammar.yml" config --quiet
python3 benchmarks/bin/run_long_context_tool_replay.py \
  --base-url http://127.0.0.1:18746/v1 --model qwen4-amd-mxfp4-smoke \
  --capture-root "$RUN_ROOT" --strict-stream-repeats 3 --capture-token-ids
```

ai-deploy run ie027-longtool-a1A9VCtV, source 5510914f1f55d927db6d2f583d7b3cb7a43f75fb.
Environment SHA256 ef4d9c3aaaf1e2c1bb9d0118139b65b38c27e87a2b91160efd016dbd3c429a26.
Session Compose SHA256 2f5ac6e4457e092a2fcd0aae612c7e29cb7710d620fb70d7d49ea233492114fa.
Live smoke and whitespace checks passed. Zero preemptions observed.
The requests ran serially. The planner's 2.33x estimate does not establish
concurrent 128K capacity. This deterministic tool result does not clear
sampled selection, peer parity or long retrieval. Original d08e2271326f
restored with control smoke and stream completion, wrapper exit 0, lease free.

## R13 retrieval and concurrent cold prompts

Same image and configuration as R12, fresh guarded session
ie027-retrieve-9Sex0IS5 from 3dc6c0844a7cd2dd8e7a17d76d92a0371b7db6af.
The [body](../../benchmarks/results/20261218-ie027/long-context/body.jsonl)
and [stream](../../benchmarks/results/20261218-ie027/long-context/stream.jsonl)
JSON retrieval gates passed all six cases with exact input IDs, expected
values and normal stops. Both 130,048-token cases retrieved the code
at offset 54,632. The schema specified the format only.

One cold pair per length, synthetic C# declarations, 256 output tokens
each. Times and rates in first-token order. Aggregate includes prefill.
Overlap estimates use per-request clocks started after the same barrier.

| Total per request | TTFT s | Decode TPS | Longest gaps s | Decode overlap s | Elapsed s | Aggregate output TPS |
|---|---|---|---|---|---|---|
| [65,536](../../benchmarks/results/20261218-ie027/long-context/pair-65280.json) | 15.16 / 36.58 | 10.89 / 103.52 | 5.80 / 0.06 | 1.99 | 39.05 | 13.11 |
| [131,072](../../benchmarks/results/20261218-ie027/long-context/pair-130816.json) | 34.67 / 79.43 | 5.48 / 89.23 | 2.74 / 0.32 | 1.75 | 82.29 | 6.22 |

Each wave submitted and completed two requests. Scheduler samples peaked at
two running and one waiting at different times. Zero preemptions and cached
prompt tokens. Accepted draft tokens were 359/453 and 348/480. These short
overlaps demonstrate feasibility only. Avoid simultaneous cold long prompts
for latency-sensitive work. No sustained limit or quality inference from
ignore-EOS generation. The delay is consistent with prefill interference.
Timing alone cannot establish its exact cause.

Run the registered qwen4-raw-json-retrieval-live and
qwen4-raw-json-retrieval-stream-live commands first. On success use
the archived ai-deploy gate/run_serving_capacity.py, now preserved verbatim
as [the R13 runner](https://gitlab.sayou.io/lance-wright/vllm-radiance/-/blob/a1ce18777e32c11a4aa33cc4dbd1a35474cce0b9/benchmarks/bin/run_serving_capacity.py)
with SHA256 8d7e47d0f63448cc0c269fdd1ad1e3487cf78c806a131132936295e6969cc3d9.

```bash
for n in 65280 130816; do
  python3 benchmarks/bin/run_serving_capacity.py --model qwen4-amd-mxfp4-smoke \
    --input-tokens "$n" --output-tokens 256 --concurrency 2 \
    --salt "${FRESH_RUN_ID:?}-$n" --output "$RUN_ROOT/pair-$n.json" || break
  curl -fsS --max-time 4 http://127.0.0.1:18746/metrics |
    awk '/^vllm:num_preemptions_total[{ ]/ {seen++; if ($NF+0!=0) bad=1} END {exit !(seen && !bad)}' || break
done
```

Control restored with health HTTP 200, smoke and stream success, exit 0,
watchdog exited and exclusive lock free. No production change.

## Owner workload recovery boundary

The historical Qwen4 benchmark operator reported token-ID requests on
/v1/completions. Radiance commit 05a13418183cfa50eeb3c810b1af40642a45d5e8
retains a witness, not its full generator. The
[CsharpDataBuilder client](https://gitlab.sayou.io/lance-wright/csharpdatabuilder/-/blob/b88fd1e3e711f82f564e0bad7ad679803e44b579/src/CsharpDataBuilder.Benchmarking/Inference/OpenAiCompatibleClient.cs#L186)
sets the completion prompt to a string. The same method at
cb63875ac0e2a72ada494ab776452c0c03de4e53 and
23465f2f2d33a10a4b2ab34c8d75eaa04cf6217c also sends text. Those clients
alone cannot reproduce that recorded request form. A separate adapter
or different runner remains possible. The original detection workload
may also differ from the earlier C# run.

For a CsharpDataBuilder run, recover the original
[run-manifest.json](https://gitlab.sayou.io/lance-wright/csharpdatabuilder/-/blob/b88fd1e3e711f82f564e0bad7ad679803e44b579/docs/benchmarking.md)
and authorized suite location. Match suite hash, task selection, runner
revision, thinking mode, endpoint protocol and grading thresholds. For
an external token-ID client, recover its pinned invocation, tokenizer,
task manifest and grading contract directly. Keep private material on
the authorized host. No substitute benchmark counts toward this gate.

### Interpreting subsequent capacity receipts

The [current runner](../../benchmarks/bin/run_serving_capacity.py) emits
wave schema 2. Prompt bundles remain schema 1. A single barrier timestamp
sets the origin for elapsed time and each request's submitted_s. TTFT and
chunk timestamps are still relative to that request. Add submitted_s
before comparing chunk times across requests. seconds_by_open_stream_count
groups positive wall time from first to last token by number of overlapping
streams. It excludes queue-only waits and instantaneous single chunks,
includes stalls inside a stream and is null on incomplete waves. It measures
client-visible overlap. Use peak_active and peak_queued separately for
scheduler activity. Historical wave estimates remain unchanged.

### R46 transfer boundaries on the R11 package

* The installed ROCm wrapper checks batch-invariant and AITER dispatch
  before the group-four branch. The eight-row branch requires a 2D input.
  No higher-rank input is split by the hook. Graph shape alone cannot count
  how often a particular kernel ran.
* The [installed normalization experiment](IE026_A08_INTEGRATION.md#post-normalization-capture-boundary)
  required a verifier observer at layer 13 in a different image. The
  tested arithmetic did not restore full verifier logits. The experiment
  does not justify enabling a model-wide FP64 route here.
* Competitive QSA traversal and the group-four wrapper do not extend
  authenticated prefill ownership to grouped verification. The original
  ownership checks remain intact. No additional route was enabled.

## R14 combined 128K image screen

[Acceptance receipt](../../benchmarks/results/20261218-ie027/acceptance.json)
on ai-deploy ie027-accept-3opObXzc. Hold. Use the R12 configuration
and source 72fb0631a0a3558761d2c7f934b9fd0c4377145e. After fresh start
run smoke and whitespace, then tool-schema-live, client-tool-live and
open-object-tool-live in order. Both wire suites passed 40/40.
Sampled required tools failed 29/30 with keypress on attempt two.

The request hash and all 30 ordered responses matched the earlier 32K
integrated run on reasoning, content, function names and argument strings,
finish and completion count. Compare the canonical sequence hashes in
the receipt. This is one reproduced sequence. It does not provide 60
independent trials or establish the cause of repeated sampling.

Use the ordered pair protocol above, same capture client SHA256
27eef7af04adabce622dc9330e2fd2d8a51c99dbd6480e445f37e7d6b58287fa.
The C# focal request matched solo 9/9 per pairing. The peer matched
solo 0/9 per pairing. Independent grouped and peer-first repeat pairs
matched 1/3 each. Peer-second matched 3/3 internally. No same-image
target-only equivalence claim. This within-image failure already rules
out promotion.

Then use the schema 2 runner at 2048 input and 128 output for C1 then
C2. For each use fresh salts, cN-{warm,measured,second,third}.json
under parameter, excluding warm from medians. Aggregate includes prefill.
TTFT and decode are medians of per-wave request medians.

| Submitted | Decode TPS | Aggregate output TPS | TTFT s | Accepted / drafted |
|---|---|---|---|---|
| 1 | 100.70 | 75.18 | 0.441 | 288/297 |
| 2 | 99.79 | 132.24 | 0.618 | 576/591 |

C2 open stream overlap was 1.075–1.085 s across measured waves.
Zero preemptions. High acceptance on synthetic declarations alone cannot
explain the remaining gap to the single-request speed target. To reproduce
the sanitized receipt, run summarize_acceptance.py CURRENT_ROOT PRIOR_ROOT
from the results directory against this session and ie027-integrated-tQ7crWft.
Original endpoint restored, smoke and stream passed, HTTP 200, wrapper exit 0 and lease free.

## IE-027-A02 matched target and speculative control

[Authorization](https://docs.google.com/document/d/1QX06xKamBdg3QvUljOwebuIcY7lR-eu-BW4C-jxlGKw/edit).
Use the R14 image ff59bd7576ae and profile. Remove only the
speculative configuration for the target arm. Both sessions start
with smoke, whitespace and the unchanged tool-schema-live gate.
The target-only run ie027-a02direct-ukhMoCxY then ran the ordered
panel directly. R14 ie027-accept-3opObXzc ran client and open-object
gates in between. Block geometry differs, 2112 direct vs 2176 speculative.

[Sampled result](../../benchmarks/results/20261218-ie027/a02-sampled.json).
All 30 argument predicates passed per arm. Direct selected the requested
action 30/30 in 123 seconds. Speculative scored 29/30 in 67 seconds,
selecting keypress at attempt two. The fixture and request digests match.
This rules out an argument grammar failure in these runs. The unseeded
samplers need not consume equal draws. A single miss cannot establish a
distribution defect or a general action error rate. R08 stops inconclusive
on causation. Preserve the failed gate. No seed changes, action filtering
or renderer workaround. For reproduction use compare_sampled.py DIRECT
SPECULATIVE in the receipt directory with the original per-run gate scripts.

[Ordered result](../../benchmarks/results/20261218-ie027/a02-order.json)
from check_order.py DIRECT SPECULATIVE (expected exit 1). Both modes
preserved the focal C# continuation. Direct peer matched solo 3/9 grouped,
3/9 peer-first and 9/9 peer-second. Speculative peer matched 0/9 in each.
These are Cartesian comparisons of three captures per mode, not nine
independent trials. The peer-second case gives a repeatable discriminator.

### A02 peer-second boundary

[Rank receipts](../../benchmarks/results/20261218-ie027/a02-head.json)
from ie027-a02rows-CDFAJz6m on R14. At the first unequal reported top
score, output index two, both ranks had identical 2048-word BF16 inputs
to compute_sample_logits and different 248320-word BF16 output hashes
before masking. The same pattern held at indices zero and one even though
their reported top scores matched. Solo logits were computed at M1, M4,
M4 and the peer in the ordered pair at M5, M8, M8. This identifies the
projection and gathering boundary. It does not assign a device kernel or
prove that this difference alone causes the later token flip.

The first diagnostic ie027-a02head-j8qE76vP raised unexpected peers on
both ranks, HTTP 500, wrapper exit 1. It wrongly required both owners on
every iteration. Keep that run excluded. The corrected observer ignores
focal-only iterations and records real owners. Position 12 occurred with
a rejected draft token and then the actual committed token. The assessor
retains both and requires a unique committed match. In the corrected
session the complete responses matched across off/on/off. The historical
peer matched including logprobs. Historical focal tokens, text and finish
matched, but the focal scores can vary across launches. Both sessions
restored the original endpoint with stream completion and released the lock.

To reproduce in a disposable guarded session, copy the installed
vllm/v1/worker/gpu/model_runner.py to runner.orig. In the receipt
directory run python3 peer_head.py PATH/runner.orig. Mount the generated
model_runner.py and peer_head.py read-only into the same installed package
and a private writable /ie027-trace. After smoke, use the R14 capture
client with --peer-solo then --paired-order focal, writing peeronly.json
and second.json under parameter/{before,on,after}. Only during on, place
the mode name peeronly or second in /ie027-trace/enabled immediately
before each call and remove it after. Run assess_peer_head.py RUN R14
with trace/ under RUN. Six CPU regression tests in test_peer_head.py cover the saved owner geometry and synthetic controls. The committed-row rule is specific to this witness with a rejected draft. Do not apply it to accepted multi-token steps.
Never use the observer in the candidate image.

### A02 owner split rejected

[Score and timing receipt](../../benchmarks/results/20261218-ie027/a02-owner.json)
and [strict direct comparison](../../benchmarks/results/20261218-ie027/a02-owner-direct.json).
In [the archived directory](../../benchmarks/results/20261218-ie027/rejected-owner-head)
build Dockerfile.ie027-owner with --network none --pull=false and
BASE resolving to R11 ff59bd7576ae. Run test_owner_head.py in the image
with this directory mounted read-only. Three CPU tests passed. The
image sha256:6e3eaf04d6e9bc820757b2bc91eb102513ff87d3266d6d70206dfdccc1ffd060
used the R14 configuration plus RADIANCE_QWEN4_OWNER_HEAD=1. It calls
the native logit path once per owner for two unsharded requests, using
host offsets to restore original ordering. The weight guard stays intact.
No probe, forced tokens or output replacement. No production wiring.

Run ie027-owner-QBWmNChQ used smoke, whitespace, R14 ordered captures
and the same short waves. It omitted the intervening single-request tool
suites. Run compare_owner_head.py R14 OWNER and check_order.py DIRECT OWNER.
The latter returned 1. Three peer-second repeats moved the first top-five
score difference from index 2 to 4. Token divergence stayed at 16. All
peer placements remained 0/9 against solo, all focal placements 9/9.
This is sufficient to reject the intervention as a standalone fix. It
does not explain the later divergence. Stop R05 before widening scope.

| Fresh launch | C1 median decode TPS | C2 median aggregate TPS | C2 median request decode TPS |
|---|---:|---:|---:|
| R14 | 100.70 | 132.24 | 99.79 |
| Owner split | 155.15 | 103.16 | 69.87 |

C1 measured 155.25, 151.41 and 155.15 after warmup. The changed branch
requires two requests, so it cannot explain the C1 improvement. Launch
variability and warm history limit attribution. The split adds a second
projection and gather for C2. No preemptions. Keep R14 as the control.

### R17 — actual token decision under A03

Use the R16 observer with IE027_PEER_FLIP=1. Run assess_flip.py RUN R14
where RUN holds private rank-local captures. Keep those on the server.
The sanitized a03-flip.json records the verified history, including
discarded draft branches. Both ranks reproduced the frozen responses
before, during and after observation. At generated index 16 (position 26)
the same committed input selected row 3 of 4 alone and 7 of 8 paired.
The BF16 head inputs differed in 2023/2048 words, relative L2 0.08126.
Scores for 4752 and 803 went from (20.625, 20.5) to (20.5, 20.625).
This rules out fixing the head alone as a way to restore feature parity.
The source of the upstream difference is still open. The original endpoint
passed the restored stream check and the experimental lease was released.

### R18 — reject the single-output dispatch extension

The R14 image derivative 50be6797e056 added only the contiguous BF16
eight-row K2048 N1 case to the group-four split behind RADIANCE_GATE4=1.
Build from the gate4 receipt directory with the R14 image as BASE.
Run test_gate4.py inside it and reuse the R16 owner comparison with
RADIANCE_GATE4 replacing RADIANCE_QWEN4_OWNER_HEAD. CPU controls passed.
Worker TP0 logged dispatch at startup. This confirms reachability,
without attributing any particular scored request to that kernel.

[Comparison](../../benchmarks/results/20261218-ie027/gate4/compare.json)
shows peer matches stayed 0/9 per placement. Peer-second first score/token
differences stayed at 2/16 in all three repeats. C1 median decode was
103 TPS and C2 aggregate 101 TPS versus R14 101 and 132 respectively
on separate launches. Drop this candidate. No serving change.

### December 4 token-ID workload recovered

The [archived report](https://drive.google.com/file/d/1TqpVoIuYHp3_rgY6Omv0Z4U_XrkgtG6U/view)
identifies csharpbenchmark 1ae7fddafeaa6d9d17b32aaf96ae0faef8940158.
The corresponding private qwen4-csharp-20261203 experiment contains
the native token-ID clients and all three task scopes. Verify these
SHA-256 pins before use. Preserve the archive and run only in fresh
scratch, as the clients resume existing files. No prompts or answers
are included here.

| Artifact | SHA-256 |
|---|---|
| bench-depth.py | 434af13e02ea78008d2e38ca83601c7274fe012c3fd9c139f36be3b44d942060 |
| bench.py | 22923a60c678c6176ad744d79848d17e607412f2d33271d2b69fe06160a7b7e5 |
| scope.json (16) | 0d50a6ee997e6269aeae13c871c37ab70307f5d2aa59c451be5220520a798908 |
| application-scope.json (20) | 8403ee653301fbab2acd6c1f768c44a65001f079d09a8b26750238c06d9c8343 |
| framework-scope.json (6) | df6eb05289eebc4cf55290f5981db3ef2e5cefffc8ef7173825841660b0014d2 |

The clients use the FP8 tokenizer, seed 3437, qwen4-dev, localhost
18746 and an 8192-token budget. The framework scope requires the
original isolated grading setup including the EF Core socket relay
from csharp-substantive-20261202. The socket is absent. Verify grader
availability and source alignment before running. These are historical
artifacts only. Identity with the owner detection workload and a new
integrated run remain unconfirmed.

### R19 — rejected proposal control

Use peer_head.install(Path("runner.orig"), taps=True) against the pinned
R14 runner for the R17 off/on/off sequence. The five DFlash2 auxiliary
tensors already exist. Hash just the peer's rows and the final head.
The taps run was ie027-taps-9ztU60S3. For the diagnostic derivative
ie027-discard-PfpT2kvL install via discard.py, mount that script adjacent
to peer_head.py, and set the empty trace/exchange marker in fresh scratch.
Never package either hook. Run assess_discard.py TAPS_ROOT EXCHANGE_ROOT.
The [receipt](../../benchmarks/results/20261218-ie027/discard.json)
retains controls including the failed full-response fidelity checks.

Call 2 rejected 3274 in both placements. The next uncommitted proposal
differed (1220 alone, 1902 paired). Swapping only that proposal in each
direction left the peer's scores and outputs unchanged on this witness.
On both ranks every committed feature digest through index 16 still
matched its own placement. All five taps and the head first differed
between placements at index 4 (position 14, call 3). No evidence the
discarded ID explains this reversal. The other request's logprobs drifted
in the trailing uninstrumented pass of both runs and the instrumented
exchange pass. Full wire equivalence failed. No claim of general cache
or state correctness. The earlier R17 control remains separate.

### R20 — seeded action diagnostic

Run seeded_actions.py OUTPUT from the private R14 staging root, with
request.json copied from the R14 tool receipt and the original fixture
and predicate under benchmarks. Launch direct then draft using the R15
and R14 profiles respectively. The stand-alone input check rejected the
saved R14 keypress. The live panel used seeds 0 through 29, then repeated
0, 1 and 2. The [sanitized rows](../../benchmarks/results/20261218-ie027/seeded)
from ie027-seeded-7cyKQKkN retain ordered function payload hashes without
response IDs. Call seeded_actions.summarize(Path("seeded")) in the
receipt directory.

Both arms passed 30/30 actions, each with three exact within-arm repeats.
Only 1/30 complete call payload hashes matched across arms. This small
panel does not establish distribution equivalence or isolate the causes
of different sampled arguments. Preserve the original 29/30 unseeded
failure. The acceptance gate must still run on the integrated candidate.

### R21 — eager matched order

Use R14 with --enforce-eager instead of compilation and graph metrics.
Generate utils.py via dispatch_inventory.py against the pinned installed
wrapper and mount it over that module only. The logger records shapes,
not frequencies or device kernel symbols. [Observed dispatch](../../benchmarks/results/20261218-ie027/eagerpeer/shapes.txt)
includes twelve eight-row group-four descriptors. N1 and vocabulary
N124160 took the SWMMAC branch at eight rows. Separate interventions
above did not fix the decision. The [order gate](../../benchmarks/results/20261218-ie027/eagerpeer/order.json)
failed in ie027-eagerpeer-yqPooc5D. Eager peer solo reproduced 4752
and peer second reproduced 803 at index 16 in all three repeats.
Graph replay is unnecessary to reproduce that failure.

### R22 — first affected committed position

The first eager observer (ie027-block-feSTkNwT) failed closed on a
trailing solo owner after the marker switched to the paired request.
No paired evidence from this attempt. Allow that one previous owner to
drain after eight captured calls and before any paired call. Keep all
other owner, width, position and committed history checks. Insert a
two-second drain after removing each marker. Nine CPU tests passed.

Use the R19 diagnostic runner with R21 eager settings and the clean
R14 wrapper. Inside vllm/models/qwen4_exp/amd mount early_peer.py and
the model.py generated by early_peer.install() from pinned model.orig.
Run assess_early.py RUN EAGER_BASELINE. Compare positions 13 and 14 on
call 3 after binding the peer to the expected physical rows. Diff tuples
give layer, boundary, argument index and differing zero-based offsets.
[Landmarks](../../benchmarks/results/20261218-ie027/early.json) from
ie027-early-zHmHpuCS agree through the sampled layer 3 operations.
Layer 7 entry already differs at position 14 on both ranks. Within the
run all responses were identical off/on/off. Compared with a separate
R21 launch the companion logprobs differ, while all response tokens,
text, finish reasons and the complete peer response match.

### R23 — retain four-row GDN normalization for further testing

The [failed probe](../../benchmarks/results/20261218-ie027/failed-gap.json)
used early_peer.install(gap=True) for layers 4–6. Within-run companion
logprob drift failed the observer gate. The earliest recorded rank-zero
difference was layer 5 gated norm output. Its second argument was not
directly captured. This suggested an intervention only.

[Observer-free comparison](../../benchmarks/results/20261218-ie027/norm4/compare.json)
and [strict order gate](../../benchmarks/results/20261218-ie027/norm4/order.json)
for ie027-norm4-7JDcRPXA. Build norm4/Dockerfile from R14 and enable
RADIANCE_GDN_NORM4=1 alongside group-four. Image
sha256:b34d3dffb5afe85dbf3d489348835549bf7c3b167c8f5c9798eeb6fc5a5e2a6f.
The installed CPU test passed and TP0 logged norm4 dispatch. This splits
only contiguous eight-token BF16 16x128 sigmoid GDN normalization with
the declared strided Z, epsilon and weight contract into two native calls.
Peer second went from 0/9 to 9/9 vs solo. Focal retained 9/9 in all
placements. Peer first and grouped each passed only 3/9. Index 12 still
fails intermittently, including on direct control. No general parity.
Median C1 decode 107.6 TPS and C2 aggregate 131.0 TPS over three warm
2048+128 trials. C2 median request decode 100.0 TPS. Preserve this as
a correctness lead, with no speedup claim against separate launches.

### R24 — verification prefix alongside prefill

Build at f4f67d2 from the R23 norm4 image with the mixed4 Dockerfile.
Enable RADIANCE_MIXED4=1 in addition to R23. This derivative
sha256:7588360dc2b6db5bf7a620e78daaa2b1619955d2ef32a18694d9edcb93f0456e
served ie027-mixed4-0g9jOf8v. It keeps the leading four verification
rows and prefill tail in distinct native BF16 projection calls when the
unpadded CPU batch metadata identifies exactly these two owners.
No scheduler, acceptance rule or model change. Dispatch logged both
15 and 18 total rows. [Comparison](../../benchmarks/results/20261218-ie027/mixed4/compare.json)
vs R23 retained 9/9 for all C# placements and peer second. Peer first
and independent peers went from 3/9 to 9/9 each. Median C1 decode
99.6 TPS, C2 aggregate 128.7 TPS (60.5 to 134.0). Do not infer stable
performance from the median. The [strict gate](../../benchmarks/results/20261218-ie027/mixed4/order.json)
still fails against the historical target-only run, which is itself
unstable. Preserve this result apart from matched modified target controls.

### Rebuilding the R25 experimental profile

At 35fe036 the source adds width one to the same mixed projection
boundary. The package now lives under upstream/vllm-qwen4-engram/ie027.
Raw experiment receipts remain under benchmarks/results. With the R14
image locally tagged and its identity verified on the qualification host:

```bash
set -eu
p=upstream/vllm-qwen4-engram
base=radiance-local:ie027-grammar-pvpcnlid
test "$(docker image inspect "$base" --format '{{.Id}}')" = sha256:ff59bd7576ae7edf0c722c441f4a344735599c2dd8e59277c92418ad6200c97e
docker build --network none --pull=false --build-arg BASE="$base" -t radiance-local:ie027-norm4 "$p/ie027/norm4"
docker build --network none --pull=false --build-arg BASE=radiance-local:ie027-norm4 -t radiance-local:ie027-mixed "$p/ie027/mixed4"
python3 "$p/ie027/mixed4/test_mixed4.py"
python3 "$p/test_ie027_profile.py"
```

The measured override compose.ie027-mixed.yml goes last after the grammar
override, with IE027_RESEARCH_CONTEXT=131072. It pins the measured image
rather than a mutable tag. A new build needs its own digest and admission.
For the matched target remove only the speculative configuration from
the final command. Confirm 2112 vs 2176 cache blocks respectively.
Keep the R14 image and override for rollback. Omit the mixed override
to revert. No probe modules, stored activations or scheduler changes.

### R25 — matched serving gate

Run ie027-directmix-bkbbiI9E served both configurations on image
04d072795901. The [unchanged gate](../../benchmarks/results/20261218-ie027/matched/order.json)
passed all within and cross-arm comparisons. Use check_order.py with
each arm exposed under its own parameter directory. Three repeats per
placement. Both roles preserved historical solo token IDs, text and
finish reason on both arms, 9/9 cross-pairs each. Logged mixed widths
1 and 4, including total rows 12/15 and 15/18 respectively. The graph
arm logged GDN norm4. This is a two-prompt result only.

[Timings](../../benchmarks/results/20261218-ie027/matched/compare.json)
and [acceptance](../../benchmarks/results/20261218-ie027/matched/summary.json)
are summarized under R-P79. DFlash2 passed both whitespace modes but the
unchanged unseeded 30-action gate again missed attempt two. The keypress
function payload matched R14 including its arguments. Keep this failure.

### R26 — position-coupled verification for sampled requests

Build the target_draw directory in the R25 package using its measured
04d072795901 base. The final compose.ie027-target-draw.yml override pins
69627fa234b68370ecbcd345c2c13cf822a12191bdeb134f94561e8cc423d1fe
and enables RADIANCE_TARGET_DRAW. Omit that override to return to R25.
The experimental path calls the native target sampler once for the
verification rows with their real request mapping, position, logits and
sampling state. A proposed token is reusable only if it equals the draw
from the preceding row and all earlier proposals matched. Return the
target draw at the first disagreement, or the bonus after a full match.
Later rows cannot influence the committed prefix. This argument requires
the verifier logits and request state at each accepted prefix to be
correct. It does not make different batched logits equivalent.

The path is limited to width three and batches containing sampled work,
without adaptive, block, fly, synthetic, watermark, replay or fused sampler
dispatch. Pure greedy batches keep the stock verifier. Run test_draw.py
inside the image on CPU from the target_draw directory. 225 paired layouts
passed. The server logged target-draw activation. The original unseeded
action gate passed 30/30 in ie027-draw-BKyxqeKU. Compare the
[seeded observations](../../benchmarks/results/20261218-ie027/draw/draft/actions.jsonl)
with seeded/direct/actions.jsonl. All 30 complete function payload hashes
and three repeats matched the R20 direct reference. This does not
establish universal sampled token identity. The [order gate](../../benchmarks/results/20261218-ie027/draw/order.json)
also passed against the R25 direct arm.

[Tool timing](../../benchmarks/results/20261218-ie027/draw/timing.json)
records 3427 output tokens over 61 seconds vs 3401 over 70 for R25.
Interior server reporting intervals accepted 1660/4020 vs 1708/4128
draft tokens. These intervals exclude the first and last partial windows.
[Greedy measurements](../../benchmarks/results/20261218-ie027/draw/compare.json)
moved to 115.5 TPS C1 and 101.5 aggregate C2. The sampled path is inactive
there. Launch variability precludes attributing the change to this patch.

## R28 · Current package at 128K

[Sanitized live evidence](../../benchmarks/results/20261218-ie027/draw/context.json)
from ie027-context-7X1Wm7mV on ai-deploy, draft fe0ef4fe7dde07be1e30d6539d98cc9c471ca6fd,
unchanged R26 image 69627fa234b6. Two R9700s, TP2, stock AMD MXFP4
checkpoint on native W4A16, FP8 KV (2.5 GiB per GPU), FP8 DFlash2 width 3,
16-thread direct io_uring BF16 Engram, 6144 scheduled tokens, two sequences,
FULL_AND_PIECEWISE with 0.61 GiB graph capture reported per rank.

Reproduce with the R26 profile and run the whitespace check, then the
GDN command above with 2176-token blocks and 6144 prefill budget. All three
cases restored 4352 cached tokens, one multi-block step and no oversized
step. Cold and resumed token IDs, text and finish reason agreed. This covers
device prefix reuse only. Repeat the R13 JSON body, stream and paired
commands in that order, then the R12 long-tool runner with three strict
stream attempts and token capture. All six JSON retrieval cases and all 12
long tool calls passed. Long-tool prompts repeat and may reuse prefixes.
The 130048-token JSON calls took 34.65 s buffered and 34.57 s streamed.
Plain unconstrained answers remain a separate question.

| Total each | TTFT s, first then second | Decode TPS | Both streams open s | Aggregate TPS including prefill | Draft accepted |
|---|---|---|---|---|---|
| 65536 | 15.37 / 36.66 | 10.97 / 94.91 | 1.94 | 13.01 | 361/447 |
| 131072 | 34.83 / 80.70 | 5.36 / 79.02 | 1.75 | 6.10 | 350/474 |

One cold synthetic pair per size with 256 generated tokens per request.
Both requests completed in each wave, peak two active and one queued
at separate instants, zero cached input tokens and zero preemptions.
For latency-sensitive work stagger cold long prompts. These waves establish
feasibility. Sustained load and owner workload acceptance remain open.

## R29 · Warm crossover

[Performance catalog R-P80](../diagnostics/RADIANCE_PERFORMANCE_CATALOG.md#r-p80--ie027-r29-reader-crossover-and-fast-launch)
records measured throughput and reproduction. Retain the existing
16-thread reader. The R26 candidate achieved 151.91 median decode
TPS on one launch and 92.51 on another. Reliable recovery remains open.

## R30 · Target execution dominates one slow launch

[Event timings and wave hashes](../../benchmarks/results/20261218-ie027/draw/split.json)
from ie027-split-rviUZsl3. The R29 A1 command used the same image with
diagnostic read-only mounts on this launch only. Reuse the output-rank
iteration timer from ie026-a12-reader-threads-FsbOftKb as iteration_timing.py
and enable --enable-logging-iteration-details. In the current gpu/model_runner.py
bracket only cudagraph_manager.run_fullgraph(batch_desc) with the timer's
mark_graph_boundary(entering=True) and mark_graph_boundary(entering=False).
The older runner lacks the mixed4 scope. Do not mount it. Source hashes
are in the receipt. Never ship the timing mounts in the serving profile.

Ten prompt/output maps including warmups matched R29 A1. Warm C1 median
decode 104.26 TPS, paired aggregate 128.88 TPS. All 243 reported single
generation request steps with four scheduled tokens are included, even
smoke, warm and pair tails where eligible. Pending events can be missing.
Median full step 31.681 ms, target 28.325 ms, graph replay 27.367 ms,
sampling plus draft 3.317 ms. Preparation median 0.885 ms and p95 31.757
ms with 20 steps above 10 ms. One 343.509 ms sample plus draft outlier
is retained. Events include host submission gaps. No kernel attribution.

At four emitted tokens per step, 150 TPS permits 26.67 ms including all
overheads. Even replay alone exceeded this budget at the median here.
Focus on the existing target graph paths and host contention first.
This diagnostic does not identify why the other launch was faster.

## R31–32 · Shared-expert stream experiment

[Fresh R31 launches](../diagnostics/RADIANCE_PERFORMANCE_CATALOG.md#r-p81--ie027-r31-shared-expert-stream-selection)
used the R26 image and compose.ie027-shared-stream.yml as the last
override. In ie027-shared-OabQGTvh the only service definition
difference from R31 A1 was the container name. Repeat the R26 natural
panel, tool gate, seeded actions and capacity commands, followed by
the R27 client and open-object runners and the R28 GDN check.

[Order comparison](../../benchmarks/results/20261218-ie027/draw/shared-order.json)
against the earlier R25 direct control passed all repeats and both
paired placements. That reference uses 2112-token blocks and the original
stream policy. The candidate uses 2176-token blocks. The separate
[verification and live gate receipt](../../benchmarks/results/20261218-ie027/draw/shared-integrated.json)
shows 24/24 across 15 cases, 30/30 unseeded tool actions, all 33
seeded records including three repeats identical to R26, 40/40 client,
40/40 open-object, four whitespace passes and three exact device
prefix resumes with 4352 cached tokens each.

After the functional requests and one warmup per concurrency, median C1
decode was 115.52 TPS and C2 aggregate was 100.92 TPS across three
measured waves each. R31 alternated concurrency and measured earlier
in each session. This third observation means the switch is insufficient
to guarantee the R31 speeds. Workload history and process identity both
changed. Retain the override as experimental. No general throughput gain
or default change follows from this panel.

## R33 · Cache geometry changes the raw comparison

[Comparison and fingerprints](../../benchmarks/results/20261218-ie027/draw/aligned.json)
from ie027-short-fldF3Yxv and ie027-aligned-xeK2jlGS, built from
R32 at 9093cb197ed39a0581afc911655abef74f448b1c. Same R26 image and
R31 stream override. Remove speculative-config and RADIANCE_TARGET_DRAW
for direct execution. Retain the full 6144 prefill budget, 131072 context,
two active sequences and 2.5 GiB FP8 KV per rank. Use the original smoke
then check_qwen4_mtp_parity.py capture. The first direct launch also
ran the natural panel before retrieval. The second direct launch added
--block-size=2176 and omitted that intervening panel. Confirm the effective
kv lcm block sizes line on each launch. Use the unmodified retrieval
runner with --mode plain --length 8192 32512, raw first and then --chat.

| Arm | Effective block | Short exact vs Dec 5 | Short exact vs new direct | Raw 8192 | Raw 32512 |
|---|---:|---:|---:|---|---|
| Direct, automatic | 2112 | 6/12 | 12/12 | exact stop | first line failed |
| DFlash2 | 2176 | 6/12 | 12/12 | first line failed | first line passed, extra text |
| Direct, aligned | 2176 | 6/12 by identity | 12/12 | first line failed | first line passed, extra text |

The earlier direct greedy control matched 12/12 too. Repeat the historical
comparison command with both new arms. The same short C# and compact
JSON mismatches begin at indices 0 and 16 across three trials each.
Keep that archived failure. All 24 R32 natural requests matched the new
automatic direct reference, and check_order passed separately.

Raw prompt IDs matched. Both raw lengths diverged between automatic
direct and draft at zero-based output indices 0 and 9 respectively.
With explicit 2176 direct, both matched draft output IDs, answer and
finish exactly. Both aligned raw answers contained the correct code and
reached the 48-token limit. Neither satisfied exact code-only formatting.
Do not describe the 32512 first-line success as an exact answer.
All six chat requests returned the exact code and stopped with equal
output IDs across arms for each length. The 32512 chat content retokenized
before rendering, so compare within endpoint only.

For future speculative comparisons capture both effective block sizes.
If different, retain the automatic run and add a direct control aligned
to the candidate where supported before attributing divergence to
verification. Match inputs and cold cache policy and report format
success separately. This result isolates an important configuration
dependency. It does not identify a faulty kernel, resolve the historical
reference mismatch or certify plain completion quality. Both guarded
sessions restored the original control and streaming, exit 0, lease free.

## R34 · BetterBench standard workload on the speculative profile

[Measured results](../../benchmarks/results/20261218-ie027/draw/standard.json)
from ie027-standard-mYqsPGf0, revision 13e76a91bab1b87a7bf4fd05b255f39feec7fddc,
R26 image with R31 override. Reuse the same guarded TP2 configuration
as R32. Inside the exclusive session after smoke, use the clean pinned
BetterBench checkout 575cc3925bac922d6ad4a39e62502673799979d9.

```bash
PYTHONPATH="$BETTERBENCH_ROOT" python benchmarks/bin/run_betterbench_receipted.py \
  "$RUN_ROOT/receipts" run --endpoint http://127.0.0.1:18746/v1 \
  --model qwen4-amd-mxfp4-smoke --config benchmarks/betterbench/standard.json \
  --corpus "$BETTERBENCH_ROOT/corpus/v1" --max-model-len 131072 --no-html \
  --out "$RUN_ROOT/results.json"
python benchmarks/bin/run_betterbench_receipted.py "$RUN_ROOT/receipts" summarize
```

This runs the standard corpus on the 128K DFlash2 serving profile.
The release registry's separate spec-off 8192 configuration remains
unrun. Verified 207 successful request receipts over 704 seconds,
including 16 category warmups, 80 measured category requests, 15 prefill
and 96 concurrency requests. Zero preemptions. Server counters include
warmups and record 50,660 accepted of 89,184 draft tokens (56.8%).
All 80 measured category responses flagged chunk/token mismatch, so
chunk intervals cannot be treated as token latency. 66 reached the
length limit. Successful requests do not establish task correctness.

Weighted single-request decode using the standard weights on category
medians was 112.81 TPS. Code 124.15, file editing 118.58, JSON 136.38,
reasoning 98.50. Achieved prefill lengths were 1525–1526, 2993–2994 and
5195–5197 tokens. These runs do not exercise the full context.

| Submitted | Peak active / waiting | Aggregate TPS | Median decode TPS | Median / p95 TTFT (s) |
|---|---|---|---|---|
| 1 | 1 / 0 | 106.33 | 118.89 | 0.109 / 0.140 |
| 2 | 2 / 1 | 147.99 | 84.26 | 0.180 / 2.093 |
| 4 | 2 / 2 | 150.37 | 84.48 | 5.012 / 8.709 |
| 8 | 2 / 6 | 156.09 | 86.00 | 12.835 / 20.988 |

Each row covers 24 completed requests. The nearest-rank p95 is
descriptive at this sample size. Active and waiting peaks were sampled
independently at one-second intervals within each wave using request
receipt offsets. The two-sequence cap was unchanged. Prefer one for
lowest latency or two for interactive throughput. Submitting eight
increased aggregate output by 5.5% over two while adding over 12 seconds
to median TTFT. No active capacity above two was demonstrated.

One-second telemetry recorded peak 17.34 GiB per GPU, peak junction
79/80 C and minimum available host memory 46.50 GiB. Net swap use
dropped by 120 KiB, which cannot exclude transient activity. Endpoint
restoration passed smoke, streaming and health. Lease free, exit 0.

## R35 · C# depth suite on the matched target and drafter

[Sanitized receipt](../../benchmarks/results/20261218-ie027/draw/quality.json)
and [offline comparison](../../benchmarks/results/20261218-ie027/draw/quality.py)
at parent c547fbd972d895758424babe333742b3162f0437. Use the R33 speculative
and explicit 2176-block direct profiles in separate guarded sessions,
respectively ie027-quality-j15dLnSh and ie027-qualitydirect-yZFo2tFt.
Change only the served name to qwen4-dev for the archived client, including
the smoke check. Restore the original endpoint after each session.
Both sessions passed restoration, streaming and health, exit 0, free lease.

Use the pinned December client and suite revision above. In a fresh private
directory per arm copy bench-depth.py unchanged. Validate scope SHA-256,
16 exact tasks, tokenizer model hashes and the 14 historical scored
prompt lengths and grades. Use the original csharp-cpt-stable-env Python
3.12 with Transformers 5.17.0, exposing the existing tiktoken 0.14.0 and
tiktoken_ext packages from qwen4-conditional-memory-20261204/deps on
PYTHONPATH. Disable GPU visibility on the CPU client. Use loopback-only
SSH forwarding to ai-deploy port 18746 and verify the served name first.
Run python bench-depth.py run and compare the resulting scope.json against
the archived file byte for byte. Run quality.py ARCHIVE DIRECT DRAFT on the
three directories. Archive rows are joined by task ID because the interrupted
historical run resumed out of order. Require both fresh runs in scope order.

Both arms returned 15/16 correct with normal stops and no preemptions.
All final answers agreed. Both missed the EF filtered-include tracking
remediation question at zero-based index 12. The December run answered
that item correctly but left two other items unscored due to infrastructure
errors. Both new arms passed those two. No accuracy improvement claim.
All completion token counts and reasoning character lengths agreed.
The archived harness does not retain complete reasoning token sequences.

Both runs generated 5004 tokens. DFlash2 accepted 2924/6276 proposed
tokens. Summed request times were 80.06 s speculative and 85.23 s direct,
including prefill and client transport. One run per arm. No decode-only
speed claim. Keep this quality comparison separate from owner acceptance.
The 20 executable and six framework tasks remain unscored on this image.
The pinned SDK digest 548d93f8… is absent locally, the available SDK
digest aff8e563… differs, and the original private EF relay is absent.
No alternate grader image, network install or host execution was used.

## R36 installed contracts on the target-draw image

[Exit codes, exact commands and fingerprints](../../benchmarks/results/20261218-ie027/draw/installed.json)
cover the immutable 69627fa234b6 image used by both R26 and R31.
All 14 commands passed with networking disabled and no GPU devices.
The Quark command checks dispatch selection only. Use the native registry
for open-object and tool grammar, with a separate native int64 check.
The ten selected upstream cache manager tests cover free-pool accounting
and DFlash window retention. They do not establish live host KV restoration.

To reproduce, mount the recorded Radiance checkout read-only at /case,
the pinned AMD model at /model and the pinned vLLM tests at /upstream/tests.
From /case run each recorded command without its first two fields
(the gate helper and label), with RADIANCE_QWEN_INT64_BOUND_COMPAT=1,
HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, PYTHONDONTWRITEBYTECODE=1
and OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1. Require ten KV passes.
Repeat the earlier Engram reader procedure with this same image.
The reader returned the requested backend in each container and passed
26/26 tests under both default pread and scoped io_uring.
The original endpoint stayed healthy throughout the offline checks at
the measured boundaries. No production configuration changed.

## R37 repeated full-context pairs with the R31 stream override

[Sanitized session](../../benchmarks/results/20261218-ie027/draw/envelope.json)
on ai-deploy, ie027-envelope-0aoKrGaY. Use the R31 compose stack at
131072 with the image from R36. Repeat R28 with the same retrieval and
long-tool commands. Run gate/run_serving_capacity.py with --concurrency 2
--output-tokens 256 for 65280 then three successive 130816 inputs,
using the distinct salts in the receipt. All four waves reached two
active requests and transiently queued one. Every request finished at
length. No preemptions or scheduler sampling errors occurred.

| Total tokens per request | First token times, faster / slower (s) | Wall (s) | Output TPS including prefill, aggregate | Median per-request decode TPS |
|---|---:|---:|---:|---:|
| 65536 | 14.85 / 35.35 | 37.75 | 13.56 | 58.84 |
| 131072 A | 34.00 / 78.66 | 81.41 | 6.29 | 49.22 |
| 131072 B | 33.83 / 76.18 | 78.66 | 6.51 | 54.40 |
| 131072 C | 33.98 / 76.45 | 78.93 | 6.49 | 54.37 |

Use two slots for throughput when both jobs can tolerate long prefill.
Peak scheduler occupancy does not imply continuous simultaneous decoding.
Three successive pairs establish repeatability over this short interval.
They do not qualify an extended soak or larger active counts.

GDN resumed 4352 cached tokens in all three cases with identical text
and IDs. All six retrieval and twelve long tool cases passed. Session
input manifest SHA256 483e3d6286ca6312438a161169385793d5eb37586fc42d43c4e7b9614bd5a7b5.
Exit 0. The candidate stopped. The original d08e2271326f experimental
endpoint passed restored health, chat, reasoning, tool and streaming
checks (one finish and DONE). Lease reacquisition succeeded.
Production stayed stopped.

## R38 mixed-context stability on a fresh R31 launch

[Strict verifier output](../../benchmarks/results/20261218-ie027/draw/soak/summary.json).
Eight complete passes, 32 waves, 192 requests, 6144 generated tokens,
1312 seconds of load. Each response finished with 32 tokens. Zero
preemptions, sampled container swap, OOMs or memory-limit events.
Peak cgroup memory 30.259 GiB, minimum available host memory at wave
boundaries 46.612 GiB, sampled GPU hotspot maxima 81 and 82 °C.

| Input tokens | Submitted per wave | Peak active | TTFT median / p95 (s) | Median request decode TPS | Median wave output TPS including prefill |
|---:|---:|---:|---:|---:|---:|
| 8192 | 16 | 2 | 16.074 / 28.745 | 21.165 | 17.706 |
| 32512 | 4 | 2 | 20.734 / 30.032 | 4.668 | 4.242 |
| 65024 | 2 | 2 | 23.247 / 31.736 | 58.764 | 2.048 |
| 130048 | 2 | 2 | 52.562 / 71.321 | 63.442 | 0.898 |

These short generations measure stability under heavy prefill. In
particular the 32K queue showed poor decode latency. Limit simultaneous
submissions to two for interactive use. This workload cannot establish
the short-context single-stream speed target or answer quality.

The [workload scripts](../../benchmarks/results/20261218-ie027/draw/soak/)
come from ai-deploy qwen4-final-image-release-live-r0ZN0GTf, changing
only the served model name in the probe. They assume port 18746,
the approved R9700 pair, cgroup v2 and nvme1n1 for host read counters.
Confirm placement before reuse. Copy both scripts into a fresh session
directory. Within the existing guarded experimental wrapper after smoke,
invoke the workload. Run the verifier after restoration and successful
session exit, from the repository root with access to the session files.

```bash
timeout -k 5 1900 bash "$RUN_DIR/soak.sh" "$RUN_DIR" "$CONTAINER"
# After wrapper exit
python3 benchmarks/bin/check_qwen4_mixed_soak.py "$RUN_DIR/soak" \
  --exit-status "$RUN_DIR/exit-status.txt" --require-wave-time
```

Session ie027-soak-kssrZRjM, image 69627fa234b6, R37 configuration.
Session input manifest SHA256 18cd104f14ad92eff9f77172a904564189d4916335593a53742896a53d568910.
The outer watchdog used the historical 40-minute soak budget including
startup and restoration, with the existing pressure checks. Exit zero.
Candidate stopped, original experimental d08e2271326f restored with
HTTP 200, chat, reasoning, tool and streaming smoke and one finish.
Lease reacquired and released. Production remained stopped.

## R39 historical direct-output boundary

[Seven saved runs](../../benchmarks/results/20261218-ie027/draw/lineage.json)
with the same checkpoint and prompt IDs. Reproduce from the ai-deploy
qualification scratch root with PYTHONPATH set to the checkout's
benchmarks/bin and run benchmarks/results/20261218-ie027/draw/lineage.py
by absolute path. The archived capture helper and current registered
comparator produced identical summaries. The script checks three
within-arm repeats per prompt and invokes the strict comparator for each
pair. No serving calls.

| Capture | Exact vs Dec 5 eager | Exact vs A07 direct | Exact vs R33 direct |
|---|---:|---:|---:|
| Dec 5 eager and separate 128K graph control | 12/12 each | 6/12 each | 6/12 each |
| Dec 9 A07 direct and width-three | 6/12 each | 12/12 each | 12/12 each |
| R33 direct, aligned direct and width-three | 6/12 each | 12/12 each | 12/12 each |

The Dec 5 and A07 eager direct compose files differ only in container
naming. Their candidate environment files differ only in image identity
(cf476bed2435 versus ca1a3709ce92). Both used 8192 context, 2048
prefill and effective block 2112. They ran on different dates, so this
brackets the discrepancy without proving a specific image layer caused it.
A07 already included the [early GDN invariant path](IE026_A08_INTEGRATION.md).
The later IE027 changes and speculative verification are unnecessary
to reproduce the historical difference.

At the first unequal token with identical history, the top-two logprob
gap for short C# changed from 0.875 to 0.1875 at position zero. Compact
JSON changed winner at position 16 with gap 0.125 in both arms. All
three trials agreed. Both tasks reached the length limit on both images.
Neither outcome establishes a superior answer or a defective baseline.
Keep the Dec 5 failure visible. Use A07 as a separate pre-IE027 regression
control. No oracle change. If isolating the historical difference, compare
the two eager image paths first, without adding DFlash2 or changing KV
geometry. This result does not explain the separate raw formatting issue.

## R40 causal control for the historical difference

[Strict comparisons and hashes](../../benchmarks/results/20261218-ie027/draw/qkvz-delta.json).
In the A07 eager direct configuration, removing a single method
assignment restored all December 5 outputs and every returned top-five
logprob sequence. The assignment redirects the GDN input QKVZ projection
at layers 0 and 1 to linear_batch_invariant. This is separate from the
GDN output projection. The two layers were tested together.

| A07 direct arm | Dec 5 exact / top-five | A07 exact / top-five | R33 aligned exact / top-five |
|---|---:|---:|---:|
| Unmodified | 6 / 0 | 12 / 12 | 12 / 12 |
| Redirect removed | 12 / 12 | 6 / 0 | 6 / 0 |

Each count is out of 12. The comparator requires exact prompt and output
IDs, text and finish. Top-five counts require every returned top-logprob
dictionary to match through the entire response. They do not establish
full vocabulary equality. The six changed responses are short C# and
compact JSON, all three trials each. No acceptance change.

Reproduction on ai-deploy, session ie027-delta-xiQVcjdZ. Use A07
ie026-a07-target-only-LiFUNyfT/target env and compose with independent
names, image ca1a3709ce92, eager TP2, 8192 context, 2048 prefill,
2112 effective block. Run A07 smoke then check_qwen4_mtp_parity.py
capture, require the original control to match A07 before proceeding.
For the second launch extract vllm/models/qwen4_exp/amd/model.py
from that image, verify original_model, and replace only line 292
keeping its indentation:

```diff
-                projection.quant_method.apply = invariant_qkvz
+                # Offline historical ablation: keep the original unquantized method.
```

Verify diagnostic_model and mount the file read-only at its original
path under /usr/local/lib/python3.14/dist-packages. Repeat smoke and
capture. Compare both arms with each recorded reference using the
registered comparator. Both historical and current 69627fa234b6 images
here (A07 and R33) have identical model.py and batch_invariant.py hashes.
No candidate edits. Both test containers stopped, original d08e2271326f
restored with health, chat, reasoning, tools and streaming, lease free.

This explains the short historical split under matched eager conditions.
It does not show which route is more accurate or whether stock projection
preserves concurrent and speculative agreement. Keep the invariant route
in the review profile pending integrated controls.

## R41 paired early GDN QKVZ decision

Keep the invariant projection in the experimental review profile. The
[stock projection](../../benchmarks/results/20261218-ie027/draw/stock-qkvz.json)
restored December 5 greedy answers but failed mandatory sampled tool
selection in both direct and DFlash2 execution. The
[invariant control](../../benchmarks/results/20261218-ie027/draw/fixed-qkvz.json)
passed both tool runs. Historical equivalence remains open.

| QKVZ | Dec 5 direct / draft | Direct vs draft short | Natural | Tool direct / draft | C1 direct / draft decode TPS | C2 direct / draft aggregate TPS |
|---|---|---|---|---|---|---|
| Stock | 12/12 each | 12/12 | 24/24 | 28/30 each | 60.12 / 158.80 | 74.55 / 132.19 |
| Invariant | 6/12 each | 12/12 | 24/24 | 30/30 each | 60.11 / 115.47 | 74.77 / 100.78 |

The exact same unseeded request was used throughout. Within each
configuration direct and speculative results.jsonl hashes matched.
Stock selected keypress on attempts 2 and 21 instead of click. No
retries or seed changes. Within-mode repeat and submission-order checks
passed. Both chat lengths returned exact answers in all arms. All raw
answers contained the requested code but exceeded the requested format
and reached length. The invariant 32512 raw first line passed separately.

Reproduce on the R31 image and stream setting, R33 aligned direct and
draft profiles (effective 2176), fresh containers. Bind model.py read-only
as in R40, first with the assignment removed and then with the unchanged
file in both modes. Confirm model.sha and block size. For each launch
run smoke, short capture, the five R33 order modes three times each,
R31 2048/128 C1 then C2 warmup and three waves each, 30 unchanged
run_tool_schema_gate.sh attempts, R33 plain raw then chat retrieval.
Compare using check_order.py, export_order.py and verify_outputs.py.
Session IDs ie027-stockqkvz-QXhaMpn8 and ie027-fixedqkvz-nUtNJrKC.
Both exited zero with no preemptions. Session exit covers restoration,
not subgate acceptance. Original endpoint restored and smoke tested,
leases reacquired and released. No production changes.

See R-P83 for costs. Historical output agreement alone would select
a profile with a measured tool regression. Neither profile clears both
contracts. Keep the Dec 5 result and avoid attributing these two tool
misses to the speculative verifier.

## R42 CPU quota period crossover

[Waves and timing](../../benchmarks/results/20261218-ie027/draw/period.json)
and [functional controls](../../benchmarks/results/20261218-ie027/draw/period-gates.json).
R31 invariant image, no model mounts. CPU budget four, effective CPUs
0–11. The 100 ms period was associated with repeating groups of three
or four streamed chunks on earlier slow and fast launches. Two fresh
sessions tested period changes without changing the budget. Both began
fast, so this comparison cannot explain or repair the slow launch mode.

| Session | Period ms | C1 median decode TPS | C1 chunk gap p95 ms | C2 aggregate TPS |
|---|---:|---:|---:|---:|
| Period | 100 | 154.84 | 47.51 | 132.81 |
| Period | 50 | 153.56 | 34.07 | 134.15 |
| Period | 25 | 153.97 | 25.66 | 140.83 |
| Period | 100 restored | 154.76 | 47.25 | 133.46 |
| History | 100 | 155.63 | 47.42 | 133.47 |
| History | 100 after functional requests | 155.10 | 47.19 | 132.92 |
| History | 25 | 155.56 | 26.56 | 141.56 |
| History | 100 restored | 154.90 | 47.36 | 131.65 |

Medians over four measured waves per shape, including the median of
per-wave p95 gaps. Gaps are between streamed chunks, which can include
multiple tokens. C1 median gap rose from about 18 to 25 ms even as its
tail improved. Do not interpret these measurements as per-token latency.
Both sessions matched R29 A1 prompt/output/finish maps, including warmups.
No preemptions or cached prompt tokens. Original endpoint restored and
smoke checked, lease free after each.

To reproduce use the R31 waves.py sequence in ie027-streams-LNmAfgLN,
2048 input, 128 output, alternating C1/C2, one warm and four measured
pairs per phase with fresh salts. Start with explicit cpu_quota 400000,
cpu_period 100000 instead of cpus. On the isolated experimental container
use docker update --cpu-period "$t" --cpu-quota "$((4*t))" "$target"
for each period change in microseconds. Assert cpu.max equals the requested
pair before measuring. Session ie027-period-EM3ZRz6C used the first schedule.
Session ie027-history-IpYS4OoW ran the second, adding R33 short
and R41 natural requests before phase two. Short 12/12 against R41 invariant
and order gate against R41 direct passed at 100 ms. Tool selection passed
30/30 at 25 ms before restoring 100 ms.

Append [period override](../../upstream/vllm-qwen4-engram/compose.ie027-period.yml)
after compose.ie027-shared-stream.yml to test cold startup. Remove it to
return to R31. Render-only profile tests passed with Compose 5.1.2 and
5.5.0. The live crossover changed period after startup. No cold-start
claim for the override or production default change.

## R43 fresh 25 ms BetterBench launch

[Receipt](../../benchmarks/results/20261218-ie027/draw/standard25.json)
from ie027-standard25-pqqOB0ib. Repeat R34 at 80ac35c11190ec21b2dd1e7eda303811678d693b
with the R42 period override at container creation. Verified cpu.max
100000 25000 before smoke. Retained build and kernel caches. 207/207
completed in 682.34 s, zero preemptions. 50852/89061 draft tokens
accepted. Two active slots. Session exited zero and restored d08e2271326f,
including chat, reasoning, tools and streaming. Lease reacquired and released.

| Submitted | Aggregate TPS R34 → R43 | Peak waiting | Median / p95 TTFT s R43 |
|---|---:|---:|---:|
| 1 | 106.33 → 106.36 | 0 | 0.109 / 0.125 |
| 2 | 147.99 → 163.08 | 1 | 0.169 / 2.092 |
| 4 | 150.37 → 169.33 | 2 | 4.673 / 8.183 |
| 8 | 156.09 → 177.29 | 6 | 12.423 / 18.023 |

Weighted single-stream decode 112.81 → 112.55 TPS. No meaningful single
request gain. All 207 ordered prompt IDs and prompt lengths matched.
All 80 measured single-stream completion lengths and finishes matched.
Four concurrency receipts changed completion length, indexed from one.

| Request | Level | Prompt ID | R34 → R43 output tokens |
|---|---:|---|---:|
| 156 | 2 | prose-style-edit | 282 → 311 |
| 172 | 4 | json-transform-medium | 145 → 144 |
| 180 | 4 | prose-style-edit | 315 → 324 |
| 204 | 8 | prose-style-edit | 289 → 400 |

Keep this as a performance comparison with a failed length comparison.
Different queue schedules, launches and CPU periods remain confounded.
These receipts omit text and token IDs. No causal claim or equivalence
pass. The original 100 ms profile remains the review baseline.

For diagnostic runs only, set RADIANCE_BETTERBENCH_TEXT_HASHES=1 on
the receipted runner. It hashes the submitted messages and independently
hashes concatenated content, reasoning and reasoning_content deltas
per request. It records finish reason. Compare these with usage and
request order. These are text fingerprints, not token IDs or a tool
call oracle. The pinned client's asyncio.to_thread and _delta_text
interfaces are required. The diagnostic adds client work and is off for
timing. Missing text on a successful request fails closed. The original
R34 and R43 measurements did not use the diagnostic.

## R44 staggered BetterBench replay fails

[Sanitized channel hashes and failed comparisons](../../benchmarks/results/20261218-ie027/draw/replay.json).
Session ie027-bbreplay-u63HOM2C, e42e68ea6cfd9a165f5362694883b1e070728f88.
Both R41 invariant arms with aligned 2176 blocks and R43 25 ms override.
The target prompts were the four R43 length mismatches. Use the following
corpus request as peer, with original generation caps. These are targeted
schedules, not reproductions of the entire original queue.

| Request | Direct solo / paired / late tokens | DFlash2 solo / paired / late tokens |
|---|---|---|
| 156 | 254 / 254 / 303 | 254 / 242 / 324 |
| 172 | 145 / 130 / 145 | 145 / 144 / 145 |
| 180 | 400 / 400 / 338 | 400 / 156 / 238 |
| 204 | 390 / 390 / 350 | 390 / 390 / 400 |

All four solo and repeated solo answers and reasoning hashes matched
within and between arms. On both arms all three late prose answers
changed. Late DFlash2 204 exhausted 400 tokens in reasoning without
answer content. Paired JSON 172 changed reasoning but retained answer
content. The direct arm alone reproduces divergence. A drafter-only
repair cannot settle it. Existing mixed4 dispatch logged widths one
and four, but no per-request schedule attribution. The direct sampler
expected speculative counters and returned zero samples. Client overlap
was verified by receipt times. Do not claim identical scheduled histories
from elapsed-time delays. Zero server preemptions, original service
restored and smoke tested, lease free. Session exit zero covers cleanup.
The comparison exits one.

Reproduce with the pinned R34 BetterBench environment. From a private
scratch session beside betterbench-pinned stage standard.json and the
current receipted runner. Use the [replay](../../benchmarks/results/20261218-ie027/draw/replay.py)
with arguments preflight and the R43 receipts directory. This checks
96 prompt IDs and rebuilds Random(99) nonce states. After each guarded
launch and smoke, replace preflight with direct/receipts or draft/receipts.
Use the [summary](../../benchmarks/results/20261218-ie027/draw/replay_summary.py)
from the session root with the runner on PYTHONPATH. Preserve the
missing-answer and reasoning-only failures. The replay logs no response
text. Next isolate mixed prefill during direct decode using a fixed
generation position and actual row metadata before assigning a kernel cause.

### R45 — direct decode at peer admission

[Focused receipts and diagnostic scripts](../../benchmarks/results/20261218-ie027/draw/focal/)
for ie027-focal-dhSZjVK1, R44 direct only. The R26 image runner differs
from the old graph timing copy. Extract the installed vllm/v1/worker/gpu/model_runner.py
as original.py and run prepare.py to check the pin and build the
diagnostic runner.py. Bind it read-only at that path and bind a private
writable trace directory at /ie027-trace. Use R44 replay instructions
with focal/replay.py, omit the two speculation counters and run
analyze.py in scratch after the panel. No output text or token IDs
exported. This observer synchronizes GPU results and cannot measure speed.

All 16 requests completed, peak two running and zero preemptions.
The client invited the peer at 24 nonempty deltas. Both traced repeats
per case first changed hidden bytes and full logit bytes at output
index 26 (zero based, position 119), exactly the first mixed step.
Before that, both matched solo. Case 204 had widths [1,55] and
first changed raw top token at 49 (solo margin 0.625, mixed tie).
Solo 390 tokens and late 287 matched their respective untraced
channel hashes. Case 156 had widths [1,57] and first changed raw
winner at 90. Both traced runs gave 340 tokens vs 221 untraced late
and 254 solo. Keep 156 as timing-sensitive evidence only. Untraced
arrival positions are unknown. These are pre-mask winners, not a
claim of sampled IDs or proof of a specific kernel mechanism.
Use 204 as the primary repair check and retain uninstrumented controls.

### R46 — isolated admission diagnostic only

[Client and receipts](../../benchmarks/results/20261218-ie027/draw/admission/)
from ie027-admit-6SuBZb1Z and ie027-admit3-QUrTXxCW. R44 image,
period and profiles, R45 client trigger after 24 nonempty deltas,
no runner tap. Scope deviation: the temporary bind changed scheduler
behavior despite the A01 scheduler exclusion. No scheduler change is
included in the package. Scratch prepare.py SHA256
7df0744be28b9ba39a06a7b12b328f21de81b2c671a80495247e547fed5b8232
produced scheduler.py SHA256
6915bc220d4dee6eb2f85054fe5fb9ac9287465dd28f11b49308b63d5c2f8eed.
One active decode skipped one turn on arrival of a short waiting prompt.
Four dispatches per arm. Analyze saved receipts with compare.py, lane
name and R45 session directory. Keep the replay client for testing
the ordinary mixed path.

Both direct and width-three DFlash2 matched R45 untraced solo for
both solo controls and all four late targets per arm (156 at 254
tokens and 204 at 390). Matched fields include message hash, prompt
length, reasoning and content hashes, output length and finish reason.
All eight peers matched R45 late peers. Peer first token arrived
before target completion in every pair (126–139 ms direct, 159–171 ms
draft). Both peaked at two running with no preemption. Speculative
counters advanced by 3537 drafted and 1476 accepted. No throughput
claim. This alters both geometry and timing. It isolates a sufficient
intervention for these two cases without identifying a kernel or
qualifying a serving repair. Continue in mixed4 with stock scheduling.

### R47 — reject mixed GDN normalization split alone

[Diagnostic patch and receipts](../../benchmarks/results/20261218-ie027/draw/admission/mixed-norm/)
for ie027-mixnorm-a9AIMAOs. Stock scheduler, R44 direct configuration.
Extract the pinned image's vllm/model_executor/layers/layernorm.py as
original.py, run prepare.py and bind layernorm.py read-only at that
module. Use R46 replay.py and compare.py with R45 controls. Existing
mixed4 metadata scopes the native norm split to the leading decode
group and prefill tail under the R23 operand checks.

TP0 logged both linear and norm splits at 58 and 56 rows, width one.
Both solo controls and four peers passed, but **0/4 late targets**
matched. Case 156 returned 340 twice vs 254 solo. Case 204 returned
399 and 287 vs 390. Peak two running, zero preemptions. First peer
TTFT 2908 ms vs 151 ms on repeat. No matched speed conclusion.
Keep this out of the serving profile. The result rules out sufficiency
of this normalization split, not an interaction with earlier operations.

### R48 — direct mixed convolution shadow

[Check and observations](../../benchmarks/results/20261218-ie027/draw/admission/conv/)
from ie027-conv-lsNamgsp. The installed container sets
VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0. Its direct-only and
mixed non-spec branches use the same fused sigmoid recurrence under
the ordinary non-ReplaySSM path, but different convolution calls.
R44 direct on stock scheduling, no R47 patch. Extract the image's
vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py
as original.py, run prepare.py and mount the generated file read-only
over that module. Run the R46 client and compare against R45. Extract
the lines after the IE027 conv marker in the worker log.

On the leading decode row, compare native single-token update using a
compact state copy in slot one against the normal mixed convolution.
At layers 0–2 both ranks reported zero unequal output and state elements
for both arrivals and both repeats (24 comparisons). This tests numeric
equality with copied strides, not bit patterns or live slot addressing.
Case 204 retained the R45 untraced late hashes twice and differed from
solo twice. Case 156 again matched neither untraced length. No evidence
to change these convolutions. This cannot rule out divergent inputs,
other sites or later operations. No timing claim from a synchronizing tap.

### R49 — first measured change across layer 3 QSA

[Probe, client and comparison](../../benchmarks/results/20261218-ie027/draw/admission/landmarks/)
from ie027-landmarks-BtrkSXiF. R44 direct profile on unchanged
scheduling. Adapted early_peer boundaries with persistent-address
non-checkpoint buffers for graph replay. Extract installed
vllm/models/qwen4_exp/amd/model.py as model.orig and
vllm/v1/worker/gpu/model_runner.py as original.py. Run prepare.py,
mount both generated files read-only over their originals and mount
private trace/ at /ie027-trace. Run the supplied R45 client variant
then analyze.py with the R45 session directory. The off cases disable
readback only. Independent R45 untraced channel controls are mandatory.

All eight case 204 records matched historical controls, including both
287-token late replies and the 390-token solo. At position 118 both
ranks and both repeats matched solo at all 32 sampled boundaries.
At 119 with query offsets [0,1,56], layers 0–2 still matched at all
four boundaries. Layer 3 attention input matched and output changed
on both ranks in both repeats. Position stamps passed. Installed
dispatch identified layer 3 as QWEN4_EXP_QSA_TRITON with FP8 KV.
This locates a boundary, not a specific kernel or cache cause. Compare
projection and attention-core outputs there before changing dispatch.

### R50 — QSA boundary within layer 3

[Capture and comparison](../../benchmarks/results/20261218-ie027/draw/admission/qsa/)
from ie027-qmarks-URjsrLny. Repeat R49 with the installed AMD
qsa.py as qsa.orig instead of model.py, substituting the generated
qsa.py and runner.py only. Reuse R49 replay.py and the R45 controls.
All eight request fingerprints matched. Both ranks on both repeats
matched at position 118. At 119 the input, projected QKV, attention
query and indexer selection matched. The first differing sampled
output was attention before sigmoid gating. Gated and projected
outputs also differed. The buffers store FP32 copies of the focal row.
This does not compare historical FP8 KV bytes.

Installed amd/ops/qsa.py SHA256
7a3891822f9121ef188ab3d080665b0fa8ef435b94bc96bbaa7ccac3f7831708
selects the tile width and target split count using query rows times
local KV heads. Test the existing mixed4 boundary at this call while
preserving the block table, request mappings and native cache writes.

### R51 — separate sparse launches in mixed4

[Direct and DFlash2 results](../../benchmarks/results/20261218-ie027/draw/admission/split/)
from ie027-qsplit-YL1nQGiJ and ie027-qsplit3-95EwAib3. R44 profiles,
stock scheduler, no observer. Use the R46 client and compare script
with R45 controls. Only the installed AMD qsa.py changed, via read-only
bind. Both files and the [experimental installer](../../upstream/vllm-qwen4-engram/ie027/mixed_qsa/install.py)
output hashed to 6ff77ac34096346c1d19ba99b2ed30bed6abb3eed226c67fd320e4a4b515c31f.
For image qualification use the R26 base and mixed_qsa Dockerfile with
that directory as build context and BASE set to the local pinned tag.
Run python3 test_split.py in that directory. Activation requires the
existing RADIANCE_MIXED4=1 ownership scope. No change to reference,
admission, KV storage, selector, or index ordering.

On this TP2 geometry one local KV head means the 56/58 direct and
59/61 speculative rows use native block_n 64 and target 8 splits as
a unit. Separate launches restore block_n 16 and target 64 for the
leading 1/4 rows. The implementation caps actual splits by useful tiles.
The tail uses native prompt geometry and the original request IDs
and shared block table. TP0 confirmed dispatch at all four sizes.

All four late targets per mode matched R45 untraced solo including
reasoning, content, length and finish, with all eight peer controls
matching and overlapping. Peak two running, zero preemptions. First
peer TTFT 3132 ms direct and 2491 ms speculative, subsequent 136–154
and 160–175 ms respectively. Investigate first-use costs separately.
Limited to two cases, two repeats and bind-mounted code. Recheck
the broader replay and integrated gates on a built image.

### R52 — packaged replay fails broader concurrency panel

[Comparison](../../benchmarks/results/20261218-ie027/draw/package/comparison.json)
and [channel receipts](../../benchmarks/results/20261218-ie027/draw/package/package.json)
from ie027-packreplay-na4cNII6. The R51 build from ce393e3 on R26
produced sha256:e0545b47edc51c5886cda1663fef352e738d9878d0d0a9cf35fcbe4688e43f1d.
Run R44 with that image and the R45 non-speculative counter subset.
Run replay_summary.py into package.json, then package/compare_package.py
with the saved R44 replay.json and package.json from the session root.
Both checks exit 1. The latter additionally requires historical direct
solo agreement and both clients receiving a first token before either
finishes in each pair.

48 requests completed. All 16 pairs overlapped with peak two running
and zero preemptions. All solo and solo-repeat targets matched R44.
Of eight concurrent targets per mode, direct matched seven and DFlash2
five. Late 180 returned 316 direct and 309 speculative tokens instead
of the 400-token length-limited solo, changing both channels. Paired
156 and 204 changed both channels on DFlash2. Peer reasoning differed
across modes for paired 156, 180 and 204. JSON 172 matched this time.
Client submission order does not identify actual mixed geometry.
Retain the focused R51 finding but reject integrated readiness. Next
localize the shared 180 failure under measured arrival geometry.

### R53–54 — case 180 arrival sensitivity after the QSA split

Use the R52 direct package with R49 graph stamps and the
[timing scripts](../../benchmarks/results/20261218-ie027/draw/package/timing/)
from ie027-case180-RyroaITw. The client submits after 24 or 36 nonempty
deltas or 500 ms. Analyze against R52. In the initial prompt the
landmark is row zero, while sampling uses the final prompt row. Compare
decode positions by hashed owner. Both ranks matched through 158 for
joins at 120 twice and 123 once. At 132 both first changed at layer 1
attention output, with the final hidden row different for the remaining
27 measured positions. That response was 255 tokens, distinct from
R52's 316-token late outcome and the 400-token solo.

[R54](../../benchmarks/results/20261218-ie027/draw/package/gdn180/)
ie027-gdn180-00dDj60K adds the installed qwen_gdn_linear_attn.py as
gdn.orig and mounts generated gdn.py there. Analyze against R52 and R53
session roots in order. Both traced 36-delta arrivals reproduced R53
channel hashes and joined at 132. Both ranks matched layer 1 input,
QKVZ, BA, core and Z. Rank 1 changed at gated normalization, then both
changed after output projection. The 36-delta readback-off control
matched solo but has no measured join. Do not claim observer-independent
reproduction or attribution of R52. R47 tested normalization alone
before QSA was repaired. Re-evaluate their combination on this witness.

### R55 — combined normalization and QSA at measured arrival

[Combined comparison](../../benchmarks/results/20261218-ie027/draw/package/gdn180/combined.json)
from ie027-combo180-83aWNpQ0-direct. Repeat R54 adding the R47
layernorm.py read-only bind on the R52 image. Both dispatches logged
58 rows and width one. Both 36-delta repeats joined at 132 and matched
all measured layer 1 points and final hidden hashes through 158 on
both ranks. All four late targets matched solo including finish and
both channels, and peers retained their R52 fingerprints. The solo
control ends at 400 tokens by length. No claim of task quality from
parity, or of resolving R52 until repeated without instrumentation.

### R56 — packaged combination passes late arrivals, fails simultaneous pairs

[Comparison](../../benchmarks/results/20261218-ie027/draw/package/combined/comparison.json)
and [channel hashes](../../benchmarks/results/20261218-ie027/draw/package/combined/package.json)
for ie027-comboreplay-Spl18Jnx. Build 47afacf in ie027/mixed_qsa with
Dockerfile.norm and BASE resolving to R52. Image
sha256:5f703a41e230d4483e66679faba37e99952b7f099dfcd9597ae68478217debfc
matched the R55 normalization and R51 QSA module hashes. Mount the
ie027 directory read-only at /checks and run python3
/checks/mixed_qsa/check_norm.py inside the image. Original norm4
and mixed ownership/fallback CPU checks passed. Repeat R52 commands
without probes. Both gates still exit 1.

All 48 requests completed, all 16 concurrent pairs overlapped, zero
preemptions. All solo, repeat and late targets matched historical solo.
Simultaneous submission matched solo for 2/4 direct and 1/4 speculative.
Both modes produced identical non-solo results for 156 (both text
channels changed) and 172 (reasoning changed, JSON content unchanged).
180 changed both channels and finish only in speculative mode, and its
peer reasoning differed between modes. Do not attribute this to the
drafter without verifying actual arrival geometry. The stock scheduler
can admit close submissions in different iterations. Inspect dual
prefill versus staggered admission for the shared 156/172 failures.

### R57 — shared prompt batch reproduced both R56 outcomes for 172

[Geometry and channel checks](../../benchmarks/results/20261218-ie027/draw/package/pairgeom/)
for ie027-pairgeom-DGqcKoXD. R56 direct image and scheduler. Extract
the installed GPU model_runner.py as original.py and mount the generated
runner.py read-only at that path. Use a private trace directory as in
R45. Run replay.py in the R44 client environment and analyze.py with
the R56 package.json. The TP0 probe hashes the sampled hidden rows on
prefill steps. Distinct exact prompt lengths identify each owner.

All eight separately admitted pairs matched solo at the end of each
prompt and on both response channels. The single joint prefill was
172, offsets [0,88,188]. Both sampled hidden rows differed and both
responses matched the differing paired results from R56 in direct and
draft. The client cannot force the server to co-batch. Do not infer
a joint prefill for cases without matching worker evidence.

### R58 — deterministic joint prefill fixture and first candidate

[Scripts and receipts](../../benchmarks/results/20261218-ie027/draw/package/pairgeom/joint/)
from ie027-pairtest-yDB42NFE, ie027-pairbarrier-5c5sKbOs and
ie027-joint-GALBgx1M. R57 plus a diagnostic extension of mixed4
to exactly two unpadded full prompts longer than eight tokens each
in NONE mode. Split compatible linear, gated norm and QSA calls by
the actual first prompt length. No production activation. Both
six-round client attempts (ordinary and HTTP body barrier) yielded
18 separately admitted pairs each. All 36 matched on both owners
but none exercised the candidate branch.

For reliable coverage extract installed radiance_mixed4.py, layernorm.py
and AMD qsa.py as mixed.orig, norm.orig and qsa.orig, run prepare.py
and mount generated files read-only at original module paths. For
this isolated test only extract vllm/v1/engine/async_llm.py as
async.orig and use queue_pair.py to mount generated async_llm.py.
The R57 pair marker gates the existing engine keep mode without
cache clearing. Resume after both inputs are enqueued, with a five
second wait bound and finally cleanup. Do not package this fixture
or measure throughput from it. Run R57 replay and analysis unchanged.
Check worker offsets for both owners before interpreting outcomes.

All nine pairs shared one prompt step. Both owners matched solo
hidden hashes and full responses for 172 and 180 across three rounds.
The 172 offsets match R57 exactly. For 156, offsets [0,57,151],
the 57-token peer matched but the 94-token target differed at prefill
and returned 294 tokens vs solo 254 in every round. This differs
from R56's 242-token result. Keep the candidate experimental and
localize the remaining 156 boundary under verified shared prefill.

### R59 — shared prefill 156 first measured difference at layer 27 MLP

[94-row comparison](../../benchmarks/results/20261218-ie027/draw/package/pairgeom/joint/tail/)
and [token 35 follow-up](../../benchmarks/results/20261218-ie027/draw/package/pairgeom/joint/tail/token35/)
on the R58 direct joint fixture. First attempt ie027-mark156-HZEBYVrK
produced zero position stamps with a conditional row-count guard.
Reject its intermediate evidence. Sessions ie027-tail156-VB3o6QxY
and ie027-token35-PxDs59qq instead use graph-stable indexed copies.
Use the installed AMD model.py as model.orig and the R57 diagnostic
runner.py as runner.orig. Generate and bind both files read-only as
in R49. Use tail/replay.py for both and pass the R58 joint session
root to the corresponding analyze.py. Require all eight history
comparisons, exact [0,57,151] offsets and target position stamps.

Both runs matched all R58 channel, length and finish records. The
three paired repeats returned 294 vs 254 solo. All 94 target rows
matched through the sampled layer 15 boundaries. At layer 31 attention
input the last 59 rows differed. At the first affected token (35),
the narrower trace matched through layer 27 MLP input, then changed
at its output on both ranks, three times each. This locates a shared
boundary but cannot distinguish routing, shared expert, routed expert
and reduction. No performance claim for instrumented runs.

### R60 — layer 27 shared gate

[Capture and checks](../../benchmarks/results/20261218-ie027/draw/package/pairgeom/joint/mlp27/)
on ie027-mlp27-ubEKLuTn. Repeat R59 token 35 with these scripts, the
same replay and R58 receipts. All eight historical checks passed. The
94-row solo and 151-row joint hooks recorded expected row counts and
the target position stamp on both ranks for all three pairs. Router
outputs (256), shared gate/up features (512) and down projection
(2048) matched. The separate scalar shared gate changed, as did shared
and combined expert outputs. This does not establish routed expert
parity. R18 tested four plus four decode rows, a different geometry.
The existing mixed linear path excludes output width one. Test only
the K2048 scalar gate when splitting two complete prompts.

### R61 — controlled dual prompt recovery

[Direct](../../benchmarks/results/20261218-ie027/draw/package/pairgeom/joint/gate.json)
and [DFlash2](../../benchmarks/results/20261218-ie027/draw/package/pairgeom/joint/gate-draft.json)
in ie027-jointgate-tVPWbsKD and ie027-joint3-hf5AWdzI. Repeat R58
adding install_gate.py on the installed layers/utils.py (utils.orig).
Direct used binds. For DFlash2 build 4e5b89b mixed_qsa/Dockerfile.joint
from the mixed_qsa directory with BASE set to the R56 tag. The installer
checks all four resulting modules against the direct hashes. Image
sha256:5f00c2afaadcc445990fa47dc6e6452c9f40029b0c060adb5425eec14b4498ec.
Run check_joint.py inside that image on CPU (passed). Use R58's queue
fixture externally, restrict the R57 probe to all-prefill batches and
point analysis to draft/receipts. Neither probe nor fixture is packaged.

Both modes produced nine verified joint batches with full solo parity
for both owners, including TP0 final prompt hidden hashes. All 24
ordered direct vs draft records matched messages, both text channels,
prompt and output counts and finish. Accepted draft token delta 3293.
The gate logged 151/57, 188/88 and 152/57 total/leading rows. The
change is limited to contiguous compatible BF16 K2048 N1 in the dual
full-prompt scope. No throughput claim or ordinary serving acceptance.

### R62 ordinary concurrency replay

Session ie027-jointreplay-ra3cwbPW repeated R52 on R61 packaged
sha256:5f00c2afaadcc445990fa47dc6e6452c9f40029b0c060adb5425eec14b4498ec
without a queue fixture or probe. See draw/package/joint/{package,comparison}.json.
All 32 targets matched R44 direct solo including reasoning and content.
All eight peer comparisons matched across modes. Both lanes had 8/8
overlapping pairs, peak two running and zero preemptions. Four joint
gate log entries in draft, none in direct. A direct pass does not prove
joint dispatch. Original d08e2271326f restored, smoke passed, lease free.
This covers the four replay cases only. Wider serving gates remain open.

### R63 integrated serving

[Sanitized measurements](../../benchmarks/results/20261218-ie027/draw/joint-integrated.json)
from ie027-jointaccept-l4RpfhaX. Repeat R41 invariant on R62 image and
25 ms period, aligned 2176 blocks. After draft chat run R32 whitespace,
client and open-object (five repeats), then device GDN resume. The
original experimental endpoint passed restoration smoke and the lease
was released.

Both modes matched R41 direct 12/12 short and passed the 24-request
order panel and 30/30 sampled tools. Draft client and open-object each
passed 40/40, whitespace passed and device resume passed 3/3. Both
returned exact chat answers at 8192 and 32512. Both raw lengths contained
the code but ran to length with extra text. Only 32512 passed first-line
matching. December 5 still matches 6/12 each. Preserve both failures.

Median of three warm 2048 input / 128 output trials after one warmup,
synthetic C# declarations. Direct vs draft single-request decode was
79.39 vs 116.97 TPS. Two active aggregate including prefill was 81.89
vs 102.10 TPS. Draft C1 median TTFT 395 ms. Single-stream speed remains
below target. These are short waves, not the owner benchmark.

### R64 CPU placement crossover

[Wave counters](../../benchmarks/results/20261218-ie027/draw/joint-cpu.json)
from ie027-jointcpu-6YqPMgxF at e7a3411, R62 package. R42 waves.py and
compare.py, same R29 controls, fixed cpu.max 100000 25000. After smoke
alternate one and two requests at 2048/128, one warm pair then four
measured pairs per phase. Use docker update --cpuset-cpus on the isolated
candidate only. Verify cpuset.cpus.effective and cpu.max each phase.
Ryzen 9600X CPUs 0–5 are distinct cores with siblings 6–11. Verify topology
on every host. No change to CPU quota.

| CPUs | Median C1 decode | C1 including prefill | C1 throttled periods | C2 aggregate |
|---|---:|---:|---:|---:|
| 0–11 | 154.45 | 106.95 | 51.5 | 142.50 |
| 0–5 | 154.28 | 106.55 | 52 | 141.83 |
| 1–4 | 199.31 | 125.54 | 14.5 | 142.37 |
| 0–11 restored | 153.98 | 105.87 | 52 | 142.19 |

All 40 waves matched historical prompt/output/finish maps. Across 32
measured waves 96/99 draft tokens accepted per request on aggregate,
zero preemptions. Throttles cover whole client invocations. Four cores
increased median C1 TTFT from 0.37 to 0.39 seconds. Launch was already
fast before changing placement. This leaves slow startup variance and
general workload benefit open. Restored old service and verified smoke
and lease release.

### R65 four-core cold container

[Evidence](../../benchmarks/results/20261218-ie027/draw/cold-cpu.json)
from ie027-coldcpu-aEOj312l. Start the R62 draft container with
cpuset 1-4 from creation. Append compose.ie027-four-core.yml after
compose.ie027-period.yml to reproduce this setting on ai-deploy after
checking CPU topology. The live test used the same field inline in the
period file. The separate override is render-tested. Omit to revert.
No host CPU reservation or filesystem cache flush.

Repeat R64 with placements 1-4, 0-11, 1-4. After one warm pair per
phase, median C1 decode was 199.64, 161.95, 200.18 TPS. C1 including
prefill was 125.30, 109.31, 125.28. C2 aggregate was 142.28, 140.44,
144.71. All 30 waves matched R29. After restoring four cores repeat
R62 draft replay. Use saved R62 direct receipts and counters as the
direct comparison arm. Only draft ran here. All 24 matched, eight
overlapping pairs, two active, no preemptions. Median of eight solo
decode rates across four cases was 127.04 TPS vs 89.10 in R62.
Separate launches confound that comparison. No attribution to placement
alone or generalization to the full corpus. Endpoint smoke and release
passed. Keep experimental pending broader workload results.

### R66 standard workload on four cores

[Sanitized evidence](../../benchmarks/results/20261218-ie027/draw/four-standard.json)
from ie027-fourstandard-3d4bGMr2 at b869b77241ebcf44381d2e487fbd8ee42c721d2c.
Repeat R43 with R62 image, append R65 four-core override, assert effective
cpuset 1-4 and cpu.max 100000 25000. Use R62 receipt runner with
RADIANCE_BETTERBENCH_TEXT_HASHES=1. No server instrumentation. Standard
phase 572.87 s. All 207 requests completed, no preemptions. Accepted
50677 of 89607 draft tokens. Restored d08e2271326f, smoke and lease passed.

| Submitted | Peak running | Peak queued | Aggregate TPS | TTFT median / p95 ms |
|---|---:|---:|---:|---:|
| 1 | 1 | 0 | 140.50 | 173 / 193 |
| 2 | 2 | 1 | 157.88 | 255 / 2368 |
| 4 | 2 | 2 | 171.88 | 4610 / 7982 |
| 8 | 2 | 6 | 167.29 | 13390 / 19109 |

Weighted single-stream decode 152.37 TPS vs R43 112.55. Runtime changes,
launch, client hashing and placement differ. Avoid attributing the whole
gain to placement. Peak throughput here came with substantial queueing.
All 207 prompt IDs and lengths matched R43. Only 156, 172, 180 and 204
changed output length. All four now match R62 direct solo on message
hash, both channel hashes, prompt and output counts and finish.

BetterBench counts reasoning within each corpus max_tokens. Excluding
warmups and prefill, 41/80 single and 54/96 concurrency requests hit
length with reasoning only. Another 25 and 31 respectively had content
but reached length. Just 14 and 11 returned content and stopped normally.
This speed panel cannot establish completed-answer quality. Preserve
these budgets and evaluate answer completion separately. Owner workload,
raw retrieval and historical gates remain distinct.

### R67 answer budget discriminator

[Replay](../../benchmarks/results/20261218-ie027/draw/answer-budget/answer.py)
and [hashes](../../benchmarks/results/20261218-ie027/draw/answer-budget/answers.jsonl)
from ie027-answer-tJnPEzcz. Same cold four-core profile as R66. Use
the R66 standard.json and pinned BetterBench path from the scratch
session root. Run python answer.py ../ie027-fourstandard-3d4bGMr2/draft/receipts
preflight to verify all 96 single-stream message hashes, including
warmups. Replace preflight with run only during guarded serving. Select
the first measured reasoning-only length finish per category. Only
max_tokens changed in the request. Hash the streamed reasoning prefix
independently of chunk boundaries. No raw responses retained.

All eight original reasoning hashes matched exact UTF-8 prefixes at
2048 output tokens allowed. Chat, code, file edit, JSON, math and
summarization produced nonblank content and stopped after 1978, 1047,
1539, 878, 228 and 194 total tokens respectively. Prose and reasoning
still reached 2048 without content. This supports budget exhaustion
for six sampled responses. Neither answer quality nor eventual completion
of the other two follows. Do not reinterpret R66 or prescribe 2048 as a
universal cap. Original endpoint restored, smoke and lease verified.

### R68 long-context integration

[Receipt](../../benchmarks/results/20261218-ie027/draw/four-long.json)
from ie027-fourlong-SehFfOTd. Repeat R37 gates on the R66 four-core
configuration. Device GDN resumed 4352 cached tokens with identical IDs
and text in 3/3 cases. JSON retrieval 6/6, long tool replay 12/12 and
whitespace checks passed. Each fresh pair reserved 256 generated tokens
per request. All eight finished at length. Two active slots observed,
zero preemptions and no sampling errors.

| Total each | TTFT faster / slower s | Aggregate including prefill TPS | Median request decode TPS |
|---|---:|---:|---:|
| 65536 | 14.40 / 35.06 | 13.24 | 40.68 |
| 131072 A | 32.73 / 75.43 | 6.45 | 34.68 |
| 131072 B | 32.85 / 73.10 | 6.68 | 39.01 |
| 131072 C | 32.85 / 73.27 | 6.67 | 39.12 |

R37 recorded 49–54 decode TPS at 128K. Image, placement, prompt salts
and launch differ. Do not infer a CPU effect or sustained throughput.
The two slots did not provide simultaneous first tokens. Original endpoint
restored, smoke and lease verified. Production remained stopped.

### R69 current-image stability

[Strict receipt](../../benchmarks/results/20261218-ie027/draw/four-soak.json)
from ie027-foursoak-lW0gO3Zp at a47b1dc3ed77ea7bb4dacdd95d370ba759ddd438.
Repeat R38 with R68 four-core configuration and compose.ie027-joint.yml
last. The original R38 scripts and repository verifier matched by SHA256.
Input manifest b80ef96c0c00ce4642ff1a9e063ab756d0ef33a5e07e511770008f540c14c15c.
Eight complete cycles over 1263 seconds, 32 waves, 192 requests, 6144
generated tokens. Peak two running at every shape. Zero preemptions,
sampled container swap or memory-limit events. Cgroup peak 31.415 GiB.
Minimum sampled host availability 46.646 GiB. Both GPU hotspots reached
82 °C at sampled boundaries.

| Input | Submitted | TTFT median / p95 s | Median wall output TPS |
|---|---:|---:|---:|
| 8192 | 16 | 15.84 / 28.05 | 18.10 |
| 32512 | 4 | 18.77 / 28.69 | 4.45 |
| 65024 | 2 | 22.39 / 30.54 | 2.11 |
| 130048 | 2 | 50.73 / 68.86 | 0.93 |

Prefill-heavy requests reserved only 32 generated tokens. Use R68 for
longer output timing. No new active-slot or task-quality claim. Wrapper
exit zero, candidate stopped, original endpoint restored with smoke and
stream checks, lease free, production unchanged.

### R70 matched C# depth tasks

[Sanitized grades and comparison](../../benchmarks/results/20261218-ie027/draw/four-quality.json).
Repeat R35 on R69 with the archived served name qwen4-dev, width-three
session ie027-fourdepth-RN0msATT then target-only ie027-fourdepthdirect-JlwbctAQ.
Use the R63 direct configuration with explicit 2176 blocks, the same four
cores and R61 image. Verified original runner hash, suite commit, fresh
scope files and historical grades. The client used CPU only.

Both scored 15/16, normal stops, zero preemptions. All final answers,
completion counts and reasoning character counts agreed. Full reasoning
token identity is unavailable. Both missed index 12, EF filtered include
tracking remediation, as in R35. The older December response passed.
No grade change or evidence that speculation caused this error.

5004 generated tokens per arm. DFlash2 accepted 2924/6276 proposals.
Sum of client request times including prefill and transport was 67.30 s
direct and 43.26 s speculative on separate launches. This is a single
paired workload observation. The pinned SDK digest remains absent on
the workstation. The 26 executable/framework tasks and owner-specific
suite identity remain outstanding.

### R71 current installed contracts

[Receipt](../../benchmarks/results/20261218-ie027/draw/joint-installed.json)
from ie027-jointcpucheck-cz6tF6Hj. Repeat R36 with the R61 image ID
and R69 environment. The two gate scripts, upstream KV test and reader
test match R36 by SHA256. All 14 commands exited zero including ten
selected KV tests. Each reader reported its requested backend and passed
26 tests. For the additional draft-head-packing-image gate, mount the
six recorded files from 0333886 at /case preserving relative paths.
Use the R36 CPU-only container settings and registry command with
-p no:cacheprovider for read-only files. INT2/INT4 packing passed and
pytest passed 19 tests plus three subtests.

No GPU devices or network in these containers. Dispatch selection does
not establish native arithmetic. The original experimental endpoint
returned HTTP 200 before and after. Lease released.

### R72 native release checks

Session ie027-native-aCQCmsAe on R61 image at 0cd10fb. Input
manifest d3d9b489eb261bc31cff7053d75319dac66de43aca47d4050c38b0f9e47df10d.
Under the guarded lease use the registry commands in order below, one
visible gfx1201 (0000:03:00.0), offline, four CPUs, 12 GiB memory, no
container swap. Use each command's own status. The wrapper exited zero
after restoring the endpoint and does not aggregate check failures.

| Registry gate | Exit | Evidence |
|---|---:|---|
| quark-mxfp4-moe-native | 0 | [12/12 cases](../../benchmarks/results/20261218-ie027/draw/native/quark.json), max relative error 0.2923% |
| dflash-independent-noise-native | 0 | [Greedy exact](../../benchmarks/results/20261218-ie027/draw/native/noise.json), max native target error 0.001725 |
| gdn-extreme-decay-native | 1 | Missing radiance_gdn at import |
| gdn-extreme-decay-h24-native | 1 | Missing radiance_gdn at import |
| r4d-attention-native | 1 | Missing r4d at import |

The last three libr4d contracts did not execute numerical comparisons.
Preserve those failures. R68 draft/start.log records Triton/FLA prefill,
Triton speculative GDN, 30 GDN_ATTN layers and ten QWEN4_EXP_QSA_TRITON
FP8 KV layers. Quark selected AITER_TRITON_MXFP4_BF16. Installing an
alternate backend to run those three tests would change the tested stack.
These isolated passes cannot certify end-to-end sampling or TP2 reduction.
Restored d08e2271326f, smoke passed and lease free.

### R73 current four-core tool equivalence

[Session and fingerprints](../../benchmarks/results/20261218-ie027/draw/four-seeded.json)
from ie027-fourseed-ELwvkwLv. Start R63 direct then draft with the
R69 four-core and joint overrides. After smoke run the original 30-attempt
tool-schema gate, then R20 seeded_actions.py for seeds 0–29 and repeats
0–2 on each arm. Both passed 30/30 unseeded with identical results.jsonl
hashes. Both 33-row action files matched the
[preserved direct records](../../benchmarks/results/20261218-ie027/seeded/direct/actions.jsonl)
byte for byte including ordered function payload hashes. All repeated
seeds agreed. This checks the sampled action fixture, not arbitrary
sampled responses. Original endpoint restored with smoke, lease free.

### R74 reject partial QKVZ redirects

[Comparison](../../benchmarks/results/20261218-ie027/draw/four-qkvz-split.json)
from ie027-qkvzsplit-Awmji1Px. Use R73 direct-only configuration,
2176 blocks. Verify R40 model.py digest
2264a838a1de886f85e9887398d032814a3ee140dc3d9c9faae00dc3f47a8a02.
Replace only the condition selecting layers (0, 1) with equality to
0 then 1 on separate launches. Mount at the R40 path read-only and
verify the loaded source file digest. After smoke run the unchanged
December comparison then the unseeded 30-attempt tool gate.

| Invariant layer | December exact | Tool gate | Failed attempt |
|---|---:|---:|---|
| 0 only | 6/12 | 29/30 | 8, click |
| 1 only | 3/12 | 29/30 | 6, keypress |

Layer 1 alone added original C# to the mismatches. Neither recovered
short C# or compact JSON. Reject both. R41 disabled both and recovered
12/12 but lost two tool calls. Keep both redirects for review with the
historical gate still failed. No evidence warrants declaring the archived
answers defective. No package change. Both diagnostic containers stopped,
original endpoint restored, smoke passed and lease released.

### R75 release review

[All 42 release entries](../../benchmarks/results/20261218-ie027/draw/review-gates.json)
at d539f5c. The 17 automatic commands passed with GPU visibility disabled
and a temporary python alias to the system python3 executable. No runtime
dependency was installed. The other 25 entries have individual evidence
or explicit limitations. Related-only means the named command remains
unverified on the final profile. In particular the default configuration
runner selects a different model. Do not infer release success from CI.

Keep the draft on hold. R74 rejected both partial projection changes.
Preserve the December reference and raw answer gate. Neither can be
declared defective from current evidence. The original owner workload
still needs a definitive runner, revision, invocation and grade contract.
The December C# exact subset is separate. Its executable and framework
companions need the original grader environment. Do not substitute a
different SDK digest or discard the failed historical rows.

### R76 four-core equivalence and tools

[Receipt](../../benchmarks/results/20261218-ie027/draw/four-verify.json).
Initial session ie027-fourverify-K08leiLl omitted run_kv_offload_restore_gate.py
from gate/ and exited before comparison, restoring the endpoint. Include
that helper and run_serving_capacity.py beside capture_grouped_mixed.py.
Verify imports with --help before startup.

Session ie027-fourverify-1FlGou2L used R73 configurations and R41 natural
order panel, raw and chat retrieval at 8192 and 32512, then both registry
tool clients on draft with five runs. Use export_order.py on each arm
and run verify_outputs.py on those exports. Both the order check and
registered comparator passed, 24 requests across 15 cases. Client and
open-object each passed 40/40. Endpoint restored, stream and health
passed, lease released.

Across modes the output IDs, text and finish matched in all four retrieval
cases. Both raw answers contained the code and ran to length. Only 32512
passed first-line matching. Chat returned exact answers and stopped.
Speculation did not introduce this failure. Keep raw 8192 failed.

### R77 reject larger prefill budget

[Matched draft receipt](../../benchmarks/results/20261218-ie027/draw/prefill8704.json)
from ie027-prefill-8vCTlvI6. Repeat the R76 draft retrieval pair with
QWEN4_PREFILL_BUDGET=8704 and matching upper histogram bucket, after
startup smoke. This allows 8192 to fit within one budget. Actual scheduler
partition was not traced. Keep 2176-token blocks for width three.

Both raw output sequences changed despite identical inputs. Both contained
the code. First-line passes fell from 1/2 to 0/2. The shorter response
now stopped, the longer reached length. Both chat responses still matched
R76 token for token and stopped correctly. Retain 6144. This comparison
does not isolate a kernel or justify changing raw completion semantics.
Restoration returned 0, original d08e2271326f healthy with streaming,
candidate stopped and lock free.

### R78 final profile reproduction

The final [render test](../../upstream/vllm-qwen4-engram/test_ie027_profile.py)
now compares the full override sequence against a separate R76 fingerprint.
Reproduce on ai-deploy in ie027-fourverify-1FlGou2L/draft with the
repository upstream/vllm-qwen4-engram directory on PYTHONPATH.

```bash
docker compose -p ie027-review --env-file candidate.env -f compose.yml \
  -f compose.ie027-period.yml -f compose.ie027-four-core.yml \
  -f compose.ie027-joint.yml config --format json |
python3 -c '
import json, sys
from test_ie027_profile import fingerprint
service = json.load(sys.stdin)["services"]["qwen4"]
assert service["security_opt"] == ["seccomp=/nvme/lexar-1/workspace/scratch/qwen4-qualification/seccomp-engram-test.json"]
service["security_opt"] = ["seccomp=/fixture/engram.json"]
print(fingerprint(service))'
sha256sum ../../seccomp-engram-test.json
```

Both renders yielded 5b1bb58fd239aa49883c79a90c3a279840717be1814c24bc90edcaf906e1195b.
The host profile matched the [December live digest](../../benchmarks/results/20261204-qwen4-candidate/engram-seccomp-profile.json).
The stopped R76 container retained the R61 image ID, CPUs 1-4, period
25000, quota 100000 and memory limit 38654705664 bytes. Read-only
mounts under /nvme/lexar-2/ai/models/qwen4-qualification were
Qwen4-35B-A3B-Quark-MXFP4-3a6923b99623cdad0d42ad68935a7fbc7d85cce5
and Qwen4-35B-A3B-Dflash2-cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7.
The fingerprint excludes instance name, networks and mount sources.
Check live paths independently at admission. No model weights were
reread and no GPU workload was launched for this comparison.

### R79 Entity Framework quality

[Sanitized scores](../../benchmarks/results/20261218-ie027/draw/ef-summary.json)
from ie027-ef-MlmmqStY. Three EF cases in archived framework order,
not the entire framework suite or an owner acceptance score. The
original private relay source was present despite the missing socket.
Use a new private socket per arm with grader_relay.py, its original
bubblewrap isolation, .NET SDK 10.0.115 and existing SQLite assemblies.
All three fixture references compiled and passed. The sole archived
response reproduced its compile failure. The other two had timed out.

Use R70 direct then draft with sequential shutdown and fresh client
directories. Verify the pinned bench.py and framework-scope.json from
R18. Use bench.py definitions before the smoke branch unchanged, check
all six IDs and settings against the scope, then select domain ef only.
Call completion on each original user prompt, extract_source on its
response, and grader_relay.call with the socket, case, source and name.
Keep seed 3437, high reasoning and 8192 output cap. No generated code
runs on the host outside the grader sandbox.

| EF index | Tokens | Direct and DFlash2 outcome |
|---|---:|---|
| 0 | 1101 | Compiled and passed |
| 1 | 8192 | Length cap, incomplete source and syntax errors |
| 2 | 583 | Normal stop, CS0246 for ArgumentNullException |

All final text, counts and reasoning character lengths matched.
Reasoning token equality was not measured. Both scored 1/3. Total
request time including transport and prefill was 128.56 s direct and
83.96 s speculative, one run each. 5582/12882 proposed tokens accepted,
zero preemptions. No evidence of a draft-specific quality regression
here. Do not repair model answers in the grader. Both candidates stopped,
original d08e2271326f restored with smoke, stream and HTTP 200, lock free.

The three Razor cases need the original Docker grader b73bf3e41bc0
and host .NET mounts together. Only ai-deploy has the image and only
the workstation has the mounted SDK. The 20 application tasks require
the pinned SDK manifest 548d93f8, whose verified Linux amd64 config
2588552431551649d5503c5553b6a6300586f25310697ad2bdc6cb702f18bbb9
is absent on both hosts, including untagged images. No images pulled.

### R80 Razor component quality

[Sanitized grades](../../benchmarks/results/20261218-ie027/draw/razor-summary.json)
from ie027-razor-ywycNmES. Repeat R79 serving and completion calls
for the three Razor cases in framework order. Use the unchanged original
bench.py settings and completion function. Compare response bytes before
grading. Retain raw code and compiler output only in private scratch.

On ai-deploy use the existing magiccodingman/vllm-radiance image at
sha256:b73bf3e41bc0a1cf7aaa5935bebe31123f549639e69b61a3ffa81acd5f7313e0.
Stage the original workstation /usr/lib/dotnet tree in private scratch.
From each tree's parent verify the digest recorded in the receipt using
`find dotnet -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum`.
Copy the five library mounts listed by grader.docker_box with symlinks
dereferenced. For razor.execute pass the original docker_box command
with only the read-only host sources redirected to these files, Docker
invoked via sudo -n and --pull=never. Preserve all container paths,
network isolation, resource limits and test logic. First require all
three fixture references to pass. Apply grader.extract_source and run
the original static render tests independently for each arm after
endpoint restoration. All six compiled and passed, with identical final
text and extracted source across modes. All finished normally.

1126 generated tokens per arm. Total client request times 15.09 s direct
and 9.01 s DFlash2, one run each excluding grading. 686/1320 proposed
tokens accepted. Zero preemptions. Original endpoint restored and smoke
tested, stream and HTTP 200 verified, candidates stopped, lease released.
Together with R79 this gives 4/6 framework tasks per mode across two
sessions. Both EF failures stand. This does not identify the owner suite.

### R81 application capture, grading deferred

[Comparison](../../benchmarks/results/20261218-ie027/draw/application.json)
and [offline summarizer](../../benchmarks/results/20261218-ie027/draw/compare_application.py).
Use R79 serving and the pinned December bench.py application branch
from fresh per-arm working directories. Import run_openai_baseline first
and defer only grade_code by returning status pending-grade, passed null
and the required image. Never score pending entries. Verify task order,
application-scope.json and clarified-contracts.json byte for byte against
the archive. Use compare_application.py ARCHIVE DIRECT DRAFT. The runner
is unchanged on disk, but grading was deliberately separated, so this
is not a full invocation of the owner gate.

Session ie027-app-KeR9s71Y hit the 400 s client bound after 15 direct
records. Server wrapper exited 124 after restoration. Verify prefix SHA
c946d8813d9b290411ea028f60de74fe1252644b9ccee294d2c628f693338a6d
before resuming via the original task-ID skip logic. Session
ie027-appresume-SkM6pYgS finished five remaining tasks then all 20
draft tasks, 600 s client bound with the original 1500 s watchdog.
Both restored d08e2271326f with smoke, HTTP 200 and stream checks,
and released the lease. No driver hang.

All 20 recorded response strings and finish reasons matched. Both arms
generated 34698 tokens. Draft accepted 20552/42429 proposed tokens.
Summed completed request times were 461.64 s direct and 282.02 s draft.
Exclude interrupted work and startup. Different restart histories prevent
a matched performance claim. Only two strings match the 18 available
historical responses. No grade transfer.

**Client limitation.** Zero-based indices 3 and 14 reached length at
8192 tokens in both arms. The archived client tests opener membership
in prompt[-4:] on a nested single-prompt batch. Both prompts contain
the opener in prompt[0][-4:] but the original test returns false.
With the FP8 tokenizer encoding_qwen4.py SHA-256
65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7,
a synthetic unfinished reasoning body became content with the nested
test. The flattened test restored the opener and the parser rejected
the incomplete block. With a closer and answer, both paths agreed.
No raw generated token IDs were saved, so the precise boundary on the
two capped responses is unknown. Keep these private and flag them for
review. Do not rewrite the historical grades or infer a server defect.
Future clients should check single-batch shape and preserve boundary
metadata before parsing.

All 20 grades still need the pinned SDK identified at R79. One workspace
also contains a PackageReference requiring the original restore procedure.

### R82 native reasoning cutoff replay

[Boundary metadata](../../benchmarks/results/20261218-ie027/draw/boundary-summary.json)
from ie027-boundary-UVElQczj on R81 draft. Replay application indices
19, 3 and 14 in that order with the unchanged bench.py completion
function, prompt construction and settings. Save the returned token_ids
before parsing in private scratch. Require the original parsed string,
finish and token count to match R81 draft. The receipt's archive field
refers to this R81 snapshot. All three matched.

All prompts were singleton batches with a thinking opener at the end
of the inner list. Index 19 closed the block and stopped normally at
247 tokens. Both 8192-token outputs had zero closer IDs. Their decoded
bodies matched the strings that the archived client treated as answers.
These two replays contain no completed answer to compile. Do not publish
the bodies or inject a closing tag. The evidence applies to this raw
completion client, not native chat or an unobserved target-only ID trace.

Use [parse_completion](../../benchmarks/bin/qwen4_completion.py) with
the original input_ids, raw choice, tokenizer and encoding_qwen4
protocol for independent checks. It returns None for length inside an
unclosed reasoning block and propagates other parser errors. Never
fall back to decoding the raw body as content. This helper preserved
index 19 and reported both cutoffs. The archived client and grading
rules remain unchanged. The registered qwen4-raw-completion-stream-cpu
suite covers singleton and flat shapes, invalid batches, disabled
thinking, empty reasoning and malformed stops. Seven tests passed.
Original service restored with smoke, stream, HTTP 200 and lease free.

### R83 separate transport success from answer completion

[Measured outcomes](../../benchmarks/results/20261218-ie027/draw/four-outcomes.json)
from the existing R66 session. No new inference. For a completed
fingerprinted standard run use
`python3 benchmarks/bin/run_betterbench_receipted.py RECEIPT_DIR outcomes`.
Keep the original summarize command for transport and stage status.
The new report verifies receipt hashes and joins measured results to
requests by exact unrounded TTFT. It rejects ambiguous matches, missing
fingerprints and incomplete concurrency levels. Single-stream matches
also check prompt ID, category, finish and completion count. The phase
results select measured requests, excluding warmups and prefill probes.

| Measured panel | Reasoning only at cap | Content at cap | Content and normal stop |
|---|---:|---:|---:|
| Single-stream categories | 41 | 25 | 14 |
| Concurrency sweep | 54 | 31 | 11 |

All ten chat and six of ten code samples were reasoning-only at length.
The other four code samples emitted content and reached length. None of
these 20 finished normally. This is separate from R82. The pinned client
observed chat delta channels directly. A content hash establishes at
least one nonempty string, not nonblank text, quality or task success.
The unchanged weighted 152.37 TPS includes reasoning and partial answers.
See R67 for the independent budget comparison.

### R84 short chat budgets and native thinking

[Paired replay](../../benchmarks/results/20261218-ie027/draw/answer-budget/effort.py)
and [channel receipts](../../benchmarks/results/20261218-ie027/draw/answer-budget/effort.jsonl).
Repeat R67 using effort.py instead of answer.py. Keep answer.py beside
the new script. Session ie027-effort-emOM0zMr used the R66 image and
four-core profile. This intentionally selects one prior reasoning-only
cutoff per category, so it cannot estimate a corpus success rate.

All eight default controls reproduced R66 channel hashes, prompt and
output counts and finish reasons. Then add only the request field
`"chat_template_kwargs": {"enable_thinking": false}`. This added
one rendered token per prompt. Keep original messages, caps, seed and
sampling. All eight emitted nonblank content without reasoning.

| Category | Original cap | Off tokens | Off finish | R67 default with 2048 cap |
|---|---:|---:|---|---|
| Chat | 200 | 200 | length | stop |
| Code | 600 | 408 | stop | stop |
| File edit | 500 | 118 | stop | stop |
| JSON | 200 | 76 | stop | stop |
| Math | 120 | 84 | stop | stop |
| Prose | 900 | 900 | length | length |
| Reasoning | 600 | 473 | stop | length |
| Summarization | 120 | 35 | stop | stop |

Consider explicit thinking-off for tight interactive budgets where the
caller wants an immediate answer. Inspect finish_reason even then. For
reasoning requests reserve additional generation space. These are
completion observations only. No answer-quality, speed or default change.
Retain R66 as measured. Zero preemptions. Original d08e2271326f restored
with smoke, streaming, HTTP 200 and lease free.

### R85 thinking-off quality cost

[Per-task grades](../../benchmarks/results/20261218-ie027/draw/thinking-quality.json)
from ie027-off-XJ60DHhN. Keep high reasoning for the tested C# workload.
The R84 short-response result does not support turning thinking off by
default. Off produced normal stops with zero parsed reasoning characters
on all 22 tasks but regressed six grades while recovering one.

| Task group | Prior high | Off |
|---|---:|---:|
| Exact C# questions | 15/16 | 13/16 |
| EF | 1/3 | 0/3 |
| Razor | 3/3 | 1/3 |
| Total | 19/22 | 14/22 |

Off recovered exact item 12 but lost items 3, 5 and 10. EF 0 and 2
compiled and failed at runtime. EF 1 and Razor 0 and 2 failed compilation.
The smaller output count (1364 vs 16006) includes the prior high EF
cutoff and says nothing about kernel speed. One observation per case
and mode, no statistical or cross-model claim.

Repeat R82 draft serving with the pinned bench-depth.py completion
function, changing only the template reasoning_effort from high to off
in a private diagnostic copy. Require the final prompt ID to be the
thinking closer. Check R70 and R79 task order and sampling settings
before generation. Run depth, EF and Razor in order, seed 3437 and
8192-token cap. Use the original exact comparator, isolated R79
relay and R80 render grader. Compare to those earlier DFlash2 runs,
which used separate sessions. This is a diagnostic comparison outside
the owner acceptance gate. No baseline changes. Draft accepted 884
of 1467 proposals and no preemptions occurred. Restored d08e2271326f,
smoke, streaming and HTTP 200 passed, lease released after grading.

### R86 active backend oracles

[Current-image receipt](../../benchmarks/results/20261218-ie027/draw/native/qwen4-oracles.json)
from ie027-oracles-GcqaHuRT on R61. Repeat R72 with one gfx1201,
offline, same memory and CPU limits. Use the R78 narrow seccomp profile,
MAX_JOBS=1, PYTHONPATH=/suite and the read-only test tree from
integrated-source-check-CShHxxqB/context/tests mounted at /suite/tests.
Overlay the original qwen4-final-image-native-oracles-bFzAVUo8/test_ple.py
at models/qwen4_exp/test_ple.py within that tree. SHA256
fc076e726563c224171f1298064a1229bb2364e3fbd1f4275a61d13e12e37377.
Use the existing offline Qwen3.5-0.8B configuration at revision
2fc06364715b967f1860aea9cf38778875588b17 for the Triton layout fixture.
No new weights. Run the registry selections in separate Python processes.

| Check | Result |
|---|---|
| qwen4-qsa-fp8-oracle | 10 passed |
| qwen4-gdn-chunk-resume | 2 seeds exact including final state, split 2112 |
| qwen4-gdn-recurrence-reference | 10 cases passed within registered tolerances |
| qwen4-gdn-triton-oracle | 3 passed |
| qwen4-engram-reader-graph | 2 per backend, buffered, pread and io_uring |
| test_amd_pinned_embedding_output_written_under_cudagraph_capture | 2 passed |

No selected pytest cases skipped. These are isolated operator checks.
Use R68 for serving at 2176 blocks. R72 inactive backend import failures
remain recorded. Original endpoint restored, smoke and stream passed,
HTTP 200, diagnostic container stopped and lease released.

### R87 scheduled resume and release ledger correction

On R61 (5f00c2afaadc), the four-core 131072 profile with only iteration
logging added passed three independent 8715-token cold and resumed
comparisons. Each cold prefill scheduled 4352 then 4363 tokens. Each
4353-token primer enabled reuse of 4352 tokens on resume, leaving a
single 4363-token prefill under the 6144 budget. The guarded run exited
zero. The draft stopped, d08e2271326f returned HTTP 200 and completed a
stream with two content chunks, one finish and DONE. The lease was free.

Recompute the [schedule receipt](../../benchmarks/results/20261218-ie027/draw/native/gdn-verified.json)
from ordered native events stripped of logger prefixes and timing.

```bash
d=benchmarks/results/20261218-ie027/draw/native
python3 benchmarks/bin/check_gdn_prefix_resume_live_steps.py "$d/gdn-steps.json" "$d/gdn-iterations.log.txt"
```

R71 used --native-registry for both checks. Credit those passes only to
qwen4-native-open-object-image and qwen4-native-grammar-image. The exact
legacy commands below each exited 1 offline on the same installed image.

```bash
python benchmarks/bin/check_qwen_open_object_schema.py
python benchmarks/bin/check_qwen_tool_grammar_image.py
```

The registry lacks the legacy _normalize_qwen_tool_schemas import.
The second test expects rejection of a rounded maximum during tag
construction. The native test checks rejection during grammar validation
instead. This distinction explains why the two results can coexist.
The [release ledger](../../benchmarks/results/20261218-ie027/draw/review-gates.json)
now records 32 passes, four import failures, one contract failure,
three related checks and two unrun gates. No release criteria changed.

### R88 reject both stock QKVZ projections on the current image

[Direct control](../../benchmarks/results/20261218-ie027/draw/four-stock-joint.json)
closes the version gap between R41 and R74. Repeat R74's inv0 arm on R61
with only the assignment to projection.quant_method.apply removed.
Verify the mounted file digest inside the container. Use smoke, December
capture and comparison, then the original 30 unseeded tool calls in order.

The historical comparison recovered 12/12. Tools passed 27/30. Attempts
1, 11 and 14 selected keypress instead of click on e12. R41 had the same
request hash but different preceding workloads and failed attempts 2 and
21. Do not infer a change in failure probability from these samples.
The R74 layer-zero-only miss was a click on e33. These are wrong actions
even when valid JSON. A syntax-only repair cannot guarantee correct
selection. Reject the stock pair for this package without spending a
second run on speculation. Retain the historical failure on the invariant
pair. No preemptions. The original endpoint passed restoration smoke,
streaming and HTTP 200. The test container stopped and the lease was free.

### R89 locate the stock action misses before parsing

[Wire comparison](../../benchmarks/results/20261218-ie027/draw/stock-tool-wire.json)
from ie027-wirestock-k2W86FHL. Repeat R88 through the same 12/12
December capture, then the first 14 calls with only return_token_ids
added. Preserve the full R88 score. This is a diagnostic prefix.

All 14 responses matched the R88 reasoning, content, ordered function
names and argument strings, finish and stop reasons. The checkpoint
vocabulary decoded explicit keypress function headers on 1, 11 and 14
and click on the other eleven. The original R88 responses had no token
IDs. This replay rules out a parser rename on the reproduced misses.
It leaves sampling, masking and target logits upstream of parsing open.
Do not rewrite actions or narrow the requested tool set.

Run against private run directories and the verified AMD checkpoint.

```bash
python3 benchmarks/results/20261218-ie027/draw/compare_tool_tokens.py \
  "$R88/direct/tool" "$R89/direct/tool" "$QWEN4_MODEL_DIR" 14
```

Replacing only the first captured ID sequence in memory with the second
one caused a wire mismatch at attempt one as expected. No raw text is
included in the receipt. Session exit zero, test container stopped,
d08e2271326f restored with smoke, HTTP 200, stream DONE and lock free.

### R90 required-tool choice at the first function name

[Name scores](../../benchmarks/results/20261218-ie027/draw/stock-tool-scores.json)
from ie027-actionprob-vhLskSje. Repeat R89 adding logprobs=true and
top_logprobs=5 only. Archive 12/12. All 14 generated token sequences
and parsed responses matched R89. Both names occupy one token after
the same header. Each miss had all three full names in its top five.

| Attempt | click log probability | keypress log probability | Generated |
|---|---:|---:|---|
| 1 | -0.252 | -1.502 | keypress |
| 11 | -1.137 | -0.387 | keypress |
| 14 | -2.128 | -0.128 | keypress |

The R61 runner applies the grammar mask before sampling
(v1/worker/gpu/model_runner.py 1781–1795). The default raw_logprobs
(config/model.py 317) uses the input logits in gpu/sample/sampler.py
170–182. These scores are not final sampling probabilities after top-p.
The expected name was available in every miss. Only the first missed
despite click leading. Greedy name selection at these same prefixes
would still miss two and would change the sampling contract. No parser,
grammar or sampler override is justified. No inference about general
failure rates or about why the target ranked keypress higher.

```bash
python3 benchmarks/results/20261218-ie027/draw/compare_tool_tokens.py \
  "$R89/direct/tool" "$R90/direct/tool" "$QWEN4_MODEL_DIR" 14
```

The helper reproduced R89's receipt byte for byte. Injected temperature
drift, changed IDs and a missing score were each rejected. The replay
is diagnostic only. Original endpoint restored with smoke, stream DONE,
HTTP 200 and free lease. No additional hardware remains allocated.

### R91 stock projection with the original medium mapping

[Matched direct controls](../../benchmarks/results/20261218-ie027/draw/stock-effort.json).
Repeat R88 from a fresh container with only medium mapped to low instead
of high in --reasoning-effort-map. Keep parameter strictness, the original
request, smoke and December capture order. The R88 and R91 manifests
matched on model.py, environment, overrides and request bytes. Both
prompts counted 484 tokens. Their reasoning instructions differ.

| Medium maps to | December exact | Sampled pass | Mean completion tokens |
|---|---:|---:|---:|
| high | 12/12 | 27/30 | 118.1 |
| low | 12/12 | 28/30 | 99.2 |

Low selected keypress on attempts 10 and 25. Reject for this candidate.
A single unseeded panel per setting cannot establish a reliability gain.
The raw greedy suite never requests medium effort. Keep the R61 invariant
pair and high mapping under review. Neither supported adjacent reasoning
level resolved both gates with stock. Avoid seed selection, silent
temperature changes, or routing by request type to recover historical
outputs. Session exit zero, draft control stopped, d08e2271326f restored
with HTTP 200, smoke and completed stream. Lease released.

### R92 Qwen4 profile coverage

[Qwen4 registry ledger](../../benchmarks/results/20261218-ie027/draw/qwen4-gates.json)
at 63cd449 records 38 passes and three unrun entries. Reproduce the
11 automatic commands with GPU visibility disabled and python pointing
to the system python3 via a temporary PATH entry.

```bash
python3 tools/radiance.py qualify qwen4 --run-auto
```

The remaining 27 passes use prior installed-image, hardware and live
receipts. R71 labels for the native open-object and grammar checks refer
to the --native-registry invocations only. R68 used the default JSON
lengths and streamed at 8192 and 130048. R87 confirmed the actual resume
R101 reproduced 128.74 and 78.02 output TPS on identical application outputs. Startup variability remains open.
R130 improves short synthetic medians against R65 in one launch. Keep the HSA override experimental.
R131 repeated the synthetic rate and matched all 24 mixed responses. R132 rejects promotion after a slow full workload and a reasoning mismatch on request 166.
R133–134 isolated a reproducible concurrent DFlash2 mismatch on coding request 163 at generated index 406. Hold for repair.
schedule. R73 unseeded results apply to the invariant pair. Preserve the
failed stock ablations separately.

LFM3, host KV retention and native MTP remain unrun for this profile.
Disk Engram provides no evidence of host KV restoration. DFlash2 parity
cannot qualify native MTP. The December comparison remains failed on
the invariant candidate. The Qwen4 and release registries overlap and
must not be summed. Neither covers every owner acceptance condition.
Keep the draft on hold.

### R93 reject three-block prefill for plain retrieval

[Matched receipts and recorded schedule](../../benchmarks/results/20261218-ie027/draw/prefill-three-blocks.json).
Repeat R77 with QWEN4_PREFILL_BUDGET=6528, upper histogram bucket
6528 and --enable-logging-iteration-details. Keep width three, 2176
blocks and the R61 image. After four smoke prefills the raw 8192
schedule was 6528 + 1664. The 32512 schedule used four 6528 chunks
and 6400. Chat suffixes were 1687 and 6422 respectively.

Across R76, R93 and R77 the original prompt ID hashes and per-endpoint
user ID hashes matched. Raw first-line scores were 1/2, 0/2 and 0/2.
All six included the requested code. None returned only that code.
The two R93 raw outputs reached length. All six chat outputs matched
the R76 direct chat control in IDs and stopped with the exact code.
For each output concatenate the AMD tiktoken.model bytes by ID using
tokenizer_config.json added tokens. Remove only the observed terminal
control on stop (248044 raw, 248046 chat) and strip outer whitespace
as in the gate. All twelve texts matched. Extra prose was generated
before detokenization. Do not truncate answers or add a hidden chat
template to raw requests. Retain 6144. No timing claim with logging.
The draft stopped, d08e2271326f returned HTTP 200 and passed smoke
and stream checks, and the lease was free.

### R94 application grader input audit

[Source extraction receipt](../../benchmarks/results/20261218-ie027/draw/application-extraction.json).
Run from the Radiance checkout with the R18 suite revision and the two
private R81 directories. The helper checks the grader hash and both raw
capture digests, then runs only the original Python source extraction
on the identical response pairs. No generated source is executed.

```bash
python3 -B benchmarks/results/20261218-ie027/draw/inspect_application.py \
  "$CSHARP_BENCHMARK_ROOT" "$R81/direct" "$R81/draft"
```

All 16 explicitly clarified declarations occur in the extracted source
after whitespace normalization. Four tasks have no such declaration
in the pinned clarification file. Text presence cannot prove compilation.

The more important finding concerns the R82 unfinished reasoning cases.
At indices 3 and 14 the archived grader recognizes 28 and 21 fenced
blocks respectively and selects the longest, yielding 1659 and 2813
characters of source. It can therefore submit intermediate code even
when no final answer was delivered. Preserve this behavior when reporting
the original grader score. Report completion separately and never present
a passing intermediate snippet as evidence of a finished response.
Keep all 20 grades pending. The pinned SDK remains absent on both hosts.

### R95 native per-request reasoning budget

[Paired client](../../benchmarks/results/20261218-ie027/draw/answer-budget/limited.py)
and [16 channel receipts](../../benchmarks/results/20261218-ie027/draw/answer-budget/limited.jsonl).
Repeat R84 on R61 with limited.py in place of effort.py. The only request
change after the controls is thinking_token_budget set to one quarter
of the original maximum completion tokens, rounded down. The default
controls reproduced all eight R66 hashes, counts and finish reasons.
Prompt lengths matched across arms. Session ie027-thinkbudget-SZcJ1gMH.

| Setting | Nonblank answer | Normal stop | Length |
|---|---:|---:|---:|
| Default high on selected cutoffs | 0/8 | 0/8 | 8/8 |
| High with native budget | 8/8 | 3/8 | 5/8 |
| R84 thinking off | 8/8 | 6/8 | 2/8 |

File edit, JSON and summarization stopped. All eight limited requests
retained reasoning and generated answer text. The code request still
reached 600 tokens. The budget is a possible explicit client option
when answer space matters. Do not change the defaults or regrade R66.
This panel tests answer presence and termination only. It cannot establish
task quality or exact enforcement of the internal reasoning token count.
Zero preemptions. Original endpoint restored with smoke and stream,
HTTP 200 and lease free. Production remained stopped.

### R96 native budget on application cutoffs

[Boundary and extraction metadata](../../benchmarks/results/20261218-ie027/draw/application-budget.jsonl)
from ie027-appbudget-BSVALWxb. Repeat R82 on the R61 DFlash2 draft.
Use the saved singleton prompt batches for 19, 3 and 14 in order.
Add only thinking_token_budget=2048 to the archived completion request
with max_tokens=8192. Preserve generated IDs privately. Parse via
benchmarks/bin/qwen4_completion.py, check the closer index and compare
the prefix up to 2048 tokens with R82. Require full identity on 19.
Run only R94's pinned extract_code on the parsed final content.

| Index | R82 finish | Budgeted finish | Generated | First closer index | Final source characters |
|---|---|---|---:|---:|---:|
| 19 | stop | stop | 247 | 0 | 1130 |
| 3 | length | stop | 3673 | 2048 | 8299 |
| 14 | length | stop | 3940 | 2048 | 10312 |

The control preserved every ID. Both cutoffs preserved the first 2048
IDs, closed reasoning at the next token and delivered a nonempty final
answer with one recognized code fence. Unlike R94 the extractor now
selects from the answer only. No source was executed. Keep this as a
separate client experiment for long coding requests. It changes sampling
constraints and cannot replace the unchanged benchmark or establish
functional quality. No global budget. Zero preemptions, draft stopped,
d08e2271326f restored with HTTP 200, smoke, stream and free lease.

### R97 matched target-only budget replay

[Pair hashes](../../benchmarks/results/20261218-ie027/draw/application-budget-pair.json).
Repeat R96 with the R81 direct configuration on R61, removing DFlash2
and target-draw, setting --block-size=2176. The client file and summary
were byte-identical. Compare private choices by index, checking raw text,
finish, full token lists and parsed content hashes. Hash token lists via
SHA-256 of Python json.dumps(ids).encode(). All 7860 IDs matched across
three serial requests. Both long outputs closed at index 2048 on both
arms. This establishes boundary parity on these cases, not a code grade.

Subtract before from metrics in each receipt. Both arms generated 7860
tokens without preemption. Direct request decode time summed to 101.542 s
and prefill to 4.033 s versus 102.750 s and 4.466 s with DFlash2.
Accepted 4682/9540 proposals (2148, 1481 and 1053 by position). No speed
win observed for this panel despite 49.1% acceptance. These are single
fresh launches without a separate budget warmup. Do not attribute the
difference to budget processing or extrapolate R66 throughput here.
The direct container stopped and d08e2271326f passed smoke, HTTP 200
and stream completion. Lease free. No production action.

### R98 launch variability predates reasoning budgets

[Three archived launches](../../benchmarks/results/20261218-ie027/draw/application-rounds.json).
From the ai-deploy qualification scratch root run application_rounds.py
from the same evidence directory via python3 on stdin. The normalized
Compose stack, candidate environment, cpu.max and smoke script matched.
Every smoke recorded 191 generated tokens, 64 drafts and 132 acceptances.

| Serial panel | Smoke decode s | Accepted / proposed | Decode ms per round |
|---|---:|---:|---:|
| R81 all 20 | 1.524 | 20552 / 42429 | 19.35 |
| R82 three, original | 2.248 | 9434 / 21594 | 31.84 |
| R96 three, budgeted | 2.397 | 4682 / 9540 | 32.31 |

Divide the delta of request_decode_time_seconds_sum by the delta of
spec_decode_num_drafts_total. This estimates amortized serial decode cost,
including host and verification work. It is not isolated drafter latency.
R96 emitted 7860 tokens in 3180 rounds. To beat the R97 direct decode
time of 101.542 s at that count required less than 31.93 ms per round.
The earlier R82 run already approached this cost without any budget.
Lower acceptance alone cannot explain the slower R96 rounds relative
to R81. Panel lengths and order differ. The smoke timing is a lead,
not an admission threshold or a reason to discard slower launches.
For a matched follow-up hold inputs constant across starts and capture
per-process affinity, cgroup throttling and GPU clocks during decode.

### R99 two matched restarts

[Host and engine deltas](../../benchmarks/results/20261218-ie027/draw/start-pair.json)
from ie027-startpair-tC4Y1Aap. Repeat R96 on two sequential fresh
containers, unchanged kernel cache. In each arm run monitor_starts.py
with the container cgroup directory as argument from the arm directory,
writing monitor.jsonl during the client window. Require identical
report bytes and raw IDs and text against R96 before marking matched
and client-done. Run compare_starts.py from the parent via stdin.

Both arms reproduced all 7860 IDs, 3180 rounds and 4682 accepted
proposals without preemption. Average round times 31.97 and 31.78 ms
yielded decode sums 101.66 and 101.05 s, close to direct 101.54 s.
Both GPUs recorded 96% median busy and median reported clocks of
3401–3407 MHz. Process leaders allowed CPUs 1–4 in all samples.
Cgroup throttling occurred in 1383/4484 and 1429/4525 periods but
accumulated just 1.13 and 0.73 seconds over the client windows.

Neither run recovered the R81 rate. This establishes repeatability
on the smaller panel, not the cause of the earlier gap. No matched
fast arm was observed. Do not infer a CPU or GPU bottleneck solely
from utilization. Both containers stopped, the original endpoint passed
smoke, HTTP 200 and stream checks, and the lease was released.

### R100 same-task decode comparison

[All 32 qualifying windows](../../benchmarks/results/20261218-ie027/draw/application-windows.json).
Run application_windows.py via stdin in the ai-deploy qualification
scratch root. Join the serial HTTP completion count after one smoke
completion with the R81 and R82 client order. Use only log intervals
with one active request, zero waiting, zero finished and zero prompt
throughput. Require one graph shape per window and three proposed
tokens per recorded full-graph execution. Reproduced on the original
unbudgeted inputs. The two panels have different preceding requests.

| Task | Run | Windows | Median output TPS | Median proposed TPS | Accepted |
|---|---|---:|---:|---:|---:|
| 3 | R81 | 6 | 118.60 | 155.395 | 45.23% |
| 3 | R82 | 10 | 72.35 | 94.20 | 44.89% |
| 14 | R81 | 6 | 116.95 | 154.645 | 40.95% |
| 14 | R82 | 10 | 70.05 | 94.18 | 41.43% |

Every selected interval used FULL, four actual and four padded tokens
with zero added rows. Both startup logs listed PYNCCL for TP. Neither
run recorded prefix hits or preemptions. The difference persists on
the same tasks with nearly identical acceptance. Graph fallback and
lower acceptance do not explain the observed gap. The logs do not
identify device kernel timings, collective transport, or GPU clock
behavior on the fast run. No change to PCIe or driver settings.

### R101 · RCCL initialization and application decode

[Matched startup observations](../../benchmarks/results/20261218-ie027/draw/rccl-pair.json)
from ie027-rcclpair-EyQfPX2Z. Repeat R99 with NCCL_DEBUG=INFO and
NCCL_DEBUG_SUBSYS=INIT,GRAPH,TUNING in both containers. Set
NCCL_MAX_NCHANNELS=1 only in the second. Keep P2P disabled.
Record each coll channels count from server.log and the unique channel
IDs using SHM/direct/direct. Divide 7860 generated tokens by the delta
in summed server decode seconds. This excludes prefill and includes reasoning.

| Requested maximum | Reported collective channels | Decode s | Output TPS | ms/round |
| --- | ---: | ---: | ---: | ---: |
| Default | 2 | 61.055 | 128.74 | 19.20 |
| 1 | 2 | 100.748 | 78.02 | 31.68 |

Both reproduced R96 IDs and text, 4682 accepted of 9540 proposals and
3180 rounds with no preemption. Both initialized channels 00 and 01 over
shared memory. Initialization does not identify per-operation channel use.
Reject the override. The requested one-channel configuration was never
confirmed. Neither the reported channel count nor a higher median GPU
clock distinguishes the faster start. The earlier smoke decode sums were
1.78 and 2.52 s respectively. Treat this as a possible early warning,
not a restart policy. No change to deployment defaults.

### R102 · Detecting slow starts without an extra request

[Reader](../../benchmarks/results/20261218-ie027/draw/startup_signal.py)
and [eleven historical observations](../../benchmarks/results/20261218-ie027/draw/startup-signal.json).
From the qualification scratch parent run the reader with the run paths
in the JSON as arguments. Use only serial application windows on this
TP2 profile. Each starts with the identical smoke script digest, four
requests, 269 input and 191 generated tokens, 64 speculative rounds,
192 draft tokens and 132 acceptances. Different smoke scripts, direct
runs and mixed-concurrency workloads are outside this comparison.

| Initial summed server decode | Starts | Subsequent ms per speculative round |
| --- | ---: | ---: |
| 1.524–1.782 s | 5 | 19.20–19.43 |
| 2.248–2.542 s | 6 | 31.68–32.31 |

For the next integrated run record the reader's two-second warning
from the before snapshot prior to client load. Retain both outcomes.
This retrospective split is descriptive. It cannot authorize rejecting
runs, restarting until fast, adjusting reported throughput or changing
production readiness. It indicates the slower regime is observable
before long application prompts arrive. Compare like startup regimes
when interpreting a change and separately report all starts.

### R103 · Capture footprint and RCCL dispatch

[Reader](../../benchmarks/results/20261218-ie027/draw/capture_signal.py)
and [observations](../../benchmarks/results/20261218-ie027/draw/capture-signal.json).
Run the reader from the scratch parent with startup-signal.json on stdin.
For R101 both ranks loaded 12.26 GiB and both servers advertised 304884 KV
tokens. Intact RCCL tuning lines show RING SIMPLE on channels 0–1 for
993280 and 1986560 byte AllGather and 32768 byte AllReduce, channel 0
for 16384 byte AllReduce in both sessions. Interleaved logs can lose
lines. Counts are observations, not device kernel counts or durations.

All five faster R102 starts logged 0.67 GiB capture on both ranks.
All six slower starts logged 0.61 GiB on one or both. **Do not use this
as a readiness gate.** R95 used a different smoke script and reached
18.10 ms/round over 2351 rounds despite 0.61/0.67 GiB. The earlier
[historical image audit](../diagnostics/RADIANCE_PERFORMANCE_CATALOG.md#cached-code-audit-of-matched-fast-and-slow-sessions)
also found mixed outcomes. Rounded memory cannot identify an allocation
or justify changing allocator settings. Keep measuring actual decode.

### R104 · Executable grading preflight

[Offline preflight](../../benchmarks/results/20261218-ie027/draw/prepare_application.py)
and [workspace receipts](../../benchmarks/results/20261218-ie027/draw/application-preflight.json).
Use the R94 command with prepare_application.py instead of inspect_application.py.
The C# suite tree eb307d4e32e7a0facd748d10d3e57b7b3f6d5d5b
at 1ae7fddafeaa6d9d17b32aaf96ae0faef8940158 resolves all 20 distinct
tasks. Both saved arms match the R94 source extraction. The preflight
binds the original response target, grader settings and relative file
hashes across 61 workspace files. Index 19 alone triggers the original
trusted restore before generated code is placed. No empty cutoff skipped.
Retain the R94 boundary warnings even if a code grade passes.

The pinned 10.0.111 SDK config remains absent from ai-deploy including
the moby and moby_history content stores. Local Docker reports a different
SDK digest. No dependency downloads or submission execution. Compare
preflight output byte for byte before grading. Keep the original Docker
isolation and distinguish infrastructure errors from failed tasks.

### R105 · Retrieval receipt ownership

The original single-answer SSE collector accepted six malformed CPU
fixtures, including a valid-looking answer assembled from choice 0
and choice 1 with a matching usage total. It also accepted data after
finish. The retrieval gate now rejects extra choices, nonzero indices,
post-finish choices and invalid token IDs. Usage-only trailers remain
valid. The non-streamed gate uses the same ownership and ID checks.
The raw first-line, chat exactness and JSON criteria are unchanged.

Run python3 -m unittest discover -s tests -p test_qwen4_raw_completion_stream.py.
All nine tests passed, including the six formerly accepted streams.
The changed CPU plan and control-plane validation passed. Changes to
qwen4_completion.py now select this suite. No live malformed stream
was established. Existing aggregate records cannot prove the original
choice indices. Apply this check during the next integrated run.

### R106 · Live retrieval with strict choice ownership

[Five commands and original responses](../../benchmarks/results/20261218-ie027/draw/retrieval-r106)
from ie027-retrieval-m4DCYnXD. Repeat R99 first arm alone using
72f65a5fdeb11a2c99ad1058b9ded82b45e6d1bc. After smoke, put the R102
reader and run_qwen4_retrieval_gate.py (as retrieval.py, SHA-256
b7be9b78db30bcacab3919bbf0a33376eb7785dd8f05a223b3e61d1c6c2f16a1)
in the session parent. Invoke panel.sh with the first arm directory
under a 420 s timeout in place of the client wait. This archival driver
collects failures as well as successes. Its exit is not the gate result.

| Endpoint and response | Streaming | Non-streaming |
| --- | --- | --- |
| Raw JSON 8192 | pass | pass |
| Raw JSON 130048 | pass | untested here |
| Chat plain and JSON 8192 | 2/2 | 2/2 |
| Raw plain 8192 | fail | fail |

All four matched pairs agree on input hash, output IDs, visible answer
and finish. Raw plain begins with a sentence containing the correct code
and ends at length 48. A stream assembly repair cannot resolve that
failure. The registered streaming JSON gate passed with normal stops.
For callers requiring an exact code, use the tested schema or native
chat. Do not reinterpret the raw prompt or truncate its response.

Observed smoke decode 2.221 s, zero preemptions. Candidate stopped,
original d08e2271326f restored with smoke, stream DONE and health 200.
Lease free, production remained stopped. Session exit zero.

### R108 · Historical parity versus instruction compliance

[Diagnostic](../../benchmarks/results/20261218-ie027/draw/answer_control.py)
and [per-trial receipts](../../benchmarks/results/20261218-ie027/draw/answer-control.json).
Use PYTHONPATH=benchmarks/bin and run answer_control.py raw FILE for
the R63 gate/archive-target-only.jsonl, direct/witness.jsonl and
draft/witness.jsonl. The maintained loader validates all four cases.
Evaluate the three literal prompts only. The original token-only input
has no assigned answer criterion. For chat run answer_control.py chat
in the R106 guarded session in place of the retrieval client. Session
ie027-answercontrol-6VHxOHyh ran R61 on ai-deploy with no schema,
no thinking, the same literal strings, temperature zero, seed 20260823,
96 output tokens and fresh cache salts. No changes to the raw comparator.

| Source | Simple output matches | Normal stops |
| --- | ---: | ---: |
| December raw | 0/9 | 3/9 |
| R63 direct raw | 0/9 | 3/9 |
| R63 DFlash2 raw | 0/9 | 3/9 |
| R108 DFlash2 chat | 3/9 | 9/9 |

The C# check recognizes a simple sealed positional record declaration,
not arbitrary valid C#. The archive repeats fenced declarations and
the R63 response describes the type in prose. Both raw JSON responses
are prose. Both raw arithmetic answers include multiple choices.
Chat returns 41 alone and puts the requested declaration and compact
JSON inside Markdown fences. Retain those six format misses. This
comparison changes prompt rendering as well as endpoint. It cannot
isolate a parser defect or justify an oracle replacement. Preserve
historical parity at 6/12 and the deployed model's actual responses.
Use explicit structured output for machine-consumed JSON.

Smoke decode 2.202 s. Zero preemptions. Experimental candidate stopped,
prior endpoint restored with smoke, stream DONE and HTTP 200, lease free.

### R110 · Separate the C# smoke prompt and the historical benchmark

[Archived commands and hashes](../../benchmarks/results/20261218-ie027/draw/historical-client.json).
The R18 FP8 tokenizer decodes PROMPTS["original_csharp"] from
check_qwen4_mtp_parity.py to “Write a detailed explanation of C# generic
interfaces.” plus a newline. The same text appears in these ai-deploy
qualification scratch scripts. Hashes refer to the observed files.

| Script | SHA-256 |
| --- | --- |
| smoke_control.py | b701d9d1da13aeffce2269f2a6c7bdbda48f36cf5b40216229c0a6d495381a9f |
| compare-control-decode.py | 067a8a2a99033b27f281bf6bc956ad38901297619ee35de11b19107357541400 |
| probe-control-stop.py | cee4351a99835fbb281b1f8f156945f246e342d5affb9a35b7053252e536730e |

The scripts use raw text, greedy sampling and a 64-token maximum.
The parity witness uses token IDs and a 96-token maximum. Neither
matches the archived benchmark's templated prompts, temperature 1,
seed 3437 and 8192-token maximum. Of 42 final archive rows, 36 had
positive prompt counts and none of those counts was 11. Exclude
missing usage from that observation. Shared prompt wording cannot
establish the original owner invocation. Preserve the separate BetterBench
concurrency, C# grading and historical parity decisions until clarified.

### R114 · Native tool dispatch and argument constraints

The R87 legacy normalizer is absent. Its failure remains recorded.
The installed Qwen4 parser routes named tools through the qwen_3_coder
structural tag. The native open-object test now resolves that key via
ToolParserManager instead of assuming registration. Require stable
repeated tag construction, preservation of the caller's request and
complete wire acceptance or rejection with XGrammar. The original ten
wire cases pass with explicit strict tools and again with strict omitted
and the candidate's parameter-level policy. This includes closed and
declared schemas as negative controls for unwanted broadening.

Run check_qwen_open_object_schema.py --native-registry in the R61
image on ai-deploy under the experimental lease, no network or devices,
two CPUs, 6 GiB memory and swap limit equal to memory. Set
RADIANCE_QWEN_INT64_BOUND_COMPAT=1. Exit 0. In a separate CPU
container setting VLLM_ENFORCE_STRICT_TOOL_CALLING=0 failed the new
dispatch assertion as expected. No live service changes or legacy waiver.

### R115 · Single-click completion

[Saved response audit](../../benchmarks/results/20261218-ie027/draw/single-click.json)
uses the jq expression in benchmarks/bin/run_tool_schema_gate.sh with
--argjson attempt 0 on each panel's raw JSON files. The manifest digest
hashes the output of sha256sum *.json in that directory. No new inference.
The historical pass and exit status are unchanged. The separate completed_click
diagnostic also requires one choice, one function call, a tool finish,
declared fields only and a completed step without a failure flag.

R63 direct and draft each scored 30/30 historically and 29/30 completed.
R73 both scored 30/30 on both measures. R88 stock direct scored 27/30
and 26/30. All three incremental misses clicked e12 but reported
stepComplete false. These are sampled outputs and do not isolate a
speculation effect. Never rewrite a model's reported completion flag.
Run python3 benchmarks/bin/check_client_tool_gate.py with jq installed
for offline controls including duplicate actions and truncated finishes.

### R116 · QKVZ graph boundary screen

[Direct receipt](../../benchmarks/results/20261218-ie027/draw/graph-split.json).
R63 first diverges from R88 on short C# at generated index zero and
compact JSON at index 16. Test whether retaining the invariant projection
at all graph capture sizes while restoring the original method for larger
operations recovers history without losing tool behavior. This boundary
uses physical rows, so a decode grouped with a large prefill can cross it.
No request content or sampling parameters determine dispatch.

Repeat R88, re-enable the layer 0 and 1 assignment from R40, saving the
bound stock apply before redirect. Inside invariant_qkvz return the saved
method for x.shape[0] > 8. Keep capture sizes 1, 2, 4, 8. Run the original
tool gate only if the twelve archived outputs match.

The Python branch reproduced all twelve stock traces including every
returned top-five dictionary. Tool results.jsonl also matched R88 byte
for byte, 27/30. The compiled range was 1–6144 with backed dynamic shapes
and evaluate_guards false. These results do not establish execution of
the intended small-row path. Reject the bare Python branch. Endpoint
d08e2271326f restored, smoke and stream passed, lease verified free.

### R117 · Reject mixed projection arithmetic at the graph boundary

[Direct receipt](../../benchmarks/results/20261218-ie027/draw/op-split.json).
Repeat R116 replacing the Python branch with this offline custom op
inside the AMD layer initializer immediately before assigning invariant_qkvz
to projection.quant_method.apply. This preserves runtime selection when
compiling a single dynamic range. Do not install in serving.

```python
                stock_apply = projection.quant_method.apply
                op_name = f"radiance::diagnostic_qkvz_{self.layer_idx}"
                seen_shapes = set()

                @torch.library.custom_op(op_name, mutates_args=())
                def split_op(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
                    m = x.shape[0]
                    if x.ndim != 2 or weight.data_ptr() != projection.weight.data_ptr():
                        raise RuntimeError("Unexpected QKVZ operands")
                    if m not in seen_shapes:
                        print("IE027_QKVZ", op_name, m, "stock" if m > 8 else "invariant", flush=True)
                        seen_shapes.add(m)
                    if m > 8:
                        return stock_apply(projection, x, None)
                    return linear_batch_invariant(x, weight, None)

                @split_op.register_fake
                def fake_split(x, weight):
                    return x.new_empty((x.shape[0], weight.shape[0]))

                def invariant_qkvz(layer, x, bias=None):
                    if bias is not None or x.dtype != torch.bfloat16 or layer.weight.dtype != torch.bfloat16:
                        raise RuntimeError("Expected bias-free BF16 QKVZ")
                    return split_op(x, layer.weight)
```

Both layer IDs logged two observations per size. The logs do not label
ranks or count graph replays. Sizes 1, 2, 4, 8 selected invariant at
capture. Prompt sizes 11, 17, 18, 23 selected stock. First-token top-five
dictionaries matched R88 in all twelve trials. Only language-neutral
remained exact. First differing token indices against stock were 12
(original C#), 13 (short C#), 12 (compact JSON) in each of three trials.
The effect therefore extends into decode even with matched initial
scores. This is not proof that all hidden states matched.

Stop at 3/12. No tool or speculative follow-up. No setting based on
request contents or gate-specific lengths is acceptable. Keep R61.
Both experimental containers stopped. The original d08e2271326f
endpoint passed restoration checks including streaming. Lease free.

### R118 · Exact code-only responses for raw clients

On the R61 review image a caller that requires a bare verification code
can add this field to the raw completion request. Use the format appropriate
to the client contract. The pattern permits both distractors and does
not specify the answer. Leave this field out for unconstrained generation.

```json
{"structured_outputs":{"regex":"[A-Z]{6,12}-[0-9]{5}"}}
```

[Panel and receipts](../../benchmarks/results/20261218-ie027/draw/retrieval-r118)
from ie027-code-7V0fjCVT on ai-deploy. Repeat the R106 first arm with
the linked panel and benchmarks/bin/run_qwen4_retrieval_gate.py as
retrieval.py (4251867424ca11559ea047d61783c5d9ae7b589470ab940949cbdb23b259d817).
The new --mode regex requires exact text without trimming and a normal
stop. The default both still runs plain and JSON only.

All four body requests (8192, 32512, 65024, 130048) and both stream
requests (8192, 130048) returned the exact requested code and stopped.
Stream and body IDs matched at both shared lengths. The same 8192
prompt IDs without the constraint produced prose and hit the 48-token
limit. Preserve that failure. This is a client option and does not
resolve general instruction following or historical equivalence.
Zero preemptions. Candidate stopped, d08e2271326f restored with HTTP
200, smoke and stream DONE. Lease verified free. No production change.

### R119 · Historical reference decision for the packaged candidate

[Direct comparisons and source hashes](../../benchmarks/results/20261218-ie027/draw/reference-lineage.json).
R39 covered earlier candidates. This comparison uses R63 integrated
responses, including the deployed graph geometry and shared expert fixes.
Run benchmarks/bin/check_qwen4_mtp_parity.py compare for each listed
reference and arm in qualification scratch. With the same loader, count
equal logprobs.top_logprobs lists per complete case and trial separately.

| Reference | R63 target | R63 DFlash2 | R88 stock target |
|---|---:|---:|---:|
| Dec 5 | 6/12 | 6/12 | 12/12 |
| Dec 9 A07 target | 12/12 | 12/12 | 6/12 |
| Dec 9 A07 DFlash2 | 12/12 | 12/12 | 6/12 |

Each R63 mode also reproduced all twelve complete top-five sequences
from its corresponding December 9 mode. Cross-mode scores differ.
Across 855 generated positions including repeats, the largest absolute
selected-token log probability difference was 0.000007228 rounded up.
All returned top-five sets matched. December 9 shows the same per-trial
maxima. This does not establish full distribution or hidden state parity.

**Historical proposal, approved in R125.** Keep both archives immutable. I recommend
using December 9 as the strict regression reference for the invariant
profile and retaining December 5 as the strict stock-profile reference
and an explicit cross-profile comparison. This would change the release
criterion and requires explicit approval. Until then December 5 remains
a failed gate. No claim that stock arithmetic is defective. R40 isolates
the method change, R117 rejects a split, R108 shows neither output meets
the literal raw instructions, and R113 establishes paired C# quality
within the invariant profile only. It cannot establish quality relative
to stock. If December 5 must remain binding for this profile, prioritize
stock tool reliability and repeat concurrent and quality qualification
on that alternative. Do not change the comparator or select seeds.

### R120 · Reproduce the startup warning

The R102 [smoke script](../../benchmarks/results/20261218-ie027/draw/gate/smoke.py)
is now pinned in the repository. Its SHA-256 is
b733ce79051d181defc672da061d480c5f1df464562a4865c665c16598473fb5.
Only run the live portion on a newly started, isolated R61 candidate
within the existing ai-deploy watchdog and lease, before any client load.
It assumes localhost port 18746 and qwen4-dev. It does not check device
ownership, acquire a lease, start a server or restore one. Keep raw
responses and metrics in the private session directory.

```bash
set -eu
d=benchmarks/results/20261218-ie027/draw
r="${RUN_ROOT:?set the guarded session path}/startup"
mkdir -m 700 "$r" "$r/gate" "$r/first"
cp "$d/gate/smoke.py" "$r/gate/"
CONTROL_CONTEXT_LEN=131072 timeout -k 5 150 python3 -E "$r/gate/smoke.py" "$r/first/stages.jsonl" >"$r/first/smoke.json"
curl -fsS --max-time 4 http://127.0.0.1:18746/metrics >"$r/first/before"
python3 -B "$d/startup_report.py" "$r/first" >"$r/report.json"
```

The [offline report](../../benchmarks/results/20261218-ie027/draw/startup-report.json)
checks the original script digest, stage order and token totals against
the R102 signal. All three saved R101 and R118 starts reached the
96-token reasoning cap. The probe establishes reasoning presence only.
The slower R101 start raised the two-second warning. The other two
did not. Do not discard, restart or grade a run from this signal.
Only a matched workload can establish the actual throughput.
Run python3 -B "$d/test_startup_report.py" offline for the warning
boundary, wrong profile, repeated stages and bad counts.

### R121 · Time to complete the owner workload

[Timing summary](../../benchmarks/results/20261218-ie027/draw/owner-timing.json)
joins the R113 grades to client request durations, including prefill,
transport, reasoning and failed responses. These sums exclude container
startup, inter-request gaps and grading. They combine separate launches.
No regeneration, new grading or workload changes.

| 42 tasks | Target | DFlash2 |
|---|---:|---:|
| Passed | 37 | 37 |
| Generated tokens | 50704 | 50704 |
| Summed client seconds | 672.60 | 418.24 |
| Output tokens per client second | 75.39 | 121.23 |
| Seconds consumed by three failed cutoffs | 323.82 | 211.87 |
| Total client time divided by passes, seconds | 18.18 | 11.30 |

Application indices 3 and 14 and EF index 1 consumed 24576 tokens in
each mode. Together they account for 50.66% of speculative client time.
R113 found different compiler errors after limiting reasoning for the
application pair. Do not assume these seconds are safely recoverable.
R102 places the four draft panels in the faster startup group. This
1.61× observation cannot establish repeatable throughput across starts
or substitute for R66 weighted decode. No production default change.

From the draw directory run python3 -B owner_quality.py and compare
with owner-quality.json, then python3 -B owner_timing.py. Recreate
application-seconds.json privately from R81 application-results.jsonl
by retaining only the raw file SHA-256 and the ordered seconds field
per arm. The reader verifies receipt identity and the panel time sums.

### R122 · Installed native Int64 wire boundary

The R61 installed-image command below passed offline on ai-deploy without
GPU devices or networking, two CPU quota, 6 GiB memory and no scope swap.
Test file SHA-256 f39b077a3c16fc135ca5c6a3c2cf26732710fb3dafcc3ca8cc3c1fa1045460e5.

```bash
python benchmarks/bin/check_qwen_open_object_schema.py --native-registry
```

The 20 existing named-tool checks and 30 new integer wire checks passed
using the actual XGrammar matcher. For explicit strict and parameter-level
strictness, test the exact Int64 maximum with compatibility off and on,
and its rounded floating export with compatibility on. Require zero and
9223372036854775807 to complete. Reject minus one, the next integer above
the maximum and a quoted maximum. Separately, a schema explicitly asking
for the integer 9223372036854775808 retained that literal through native
tag construction and failed grammar validation even with compatibility
enabled. Request unchanged. This covers compiler and matcher behavior,
not sampled selection. The R87 legacy failure at tag construction remains
recorded. Do not insert a private legacy normalizer into the Qwen4 path.

### R123 · Verify staged model files before deployment review

[SHA-256 manifest](../../upstream/vllm-qwen4-engram/ie027/checkpoints.sha256)
for [AMD Quark](https://huggingface.co/amd/Qwen4-35B-A3B-Quark-MXFP4/commit/3a6923b99623cdad0d42ad68935a7fbc7d85cce5)
and [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/commit/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7).
For each exact revision query the Hugging Face model revision API with
blobs=true. Check returned SHA and file sizes. Use the publisher LFS
SHA-256 directly. For Git blobs compare the local Git blob object ID
to blobId before taking SHA-256 of the raw bytes. Sort within each
repository by filename. Exclude README.md and .gitattributes only.
The tokenizer-compat subtree is included.

On ai-deploy in a quiet window under the existing exclusive experimental
lease, from the repository root, run once at staging or after asset changes:

```bash
d="$PWD/upstream/vllm-qwen4-engram/ie027"
timeout 240 bash "$d/check_checkpoints.sh" "$d/checkpoints.sha256"
```

Scratch receipt ie027-assets-CG6XyPA3 verified 53 files totaling
67,169,917,518 bytes including 33 target shards and the draft weights.
The pinned list digest is 59c524d272cedaeab60199efec809df5144c52c1a6260c7b7dec4b67647300dd.
An empty list failed. The checker uses serial direct reads for files
at least 16 MiB on the measured mount. It verifies listed data only,
does not certify the absence of extra files and is not a startup hook.
The mapped PCI identities and R107 seccomp digest matched on inspection.
No service interruption. Endpoint HTTP 200 and free lease confirmed.

### R125 · Owner-approved strict historical references

The owner approved R119 after R124. December 5 binds stock QKVZ.
December 9 binds invariant QKVZ, using the corresponding target-only
or width-three archive. This supersedes the earlier cross-profile hold
only. The comparator still requires exact prompt IDs, generated IDs,
text and finish for every case and repetition. Preserve normal MTP
comparisons, the C# suite, sampled tools and all other gates.

[All four reports](../../benchmarks/results/20261218-ie027/draw/approved-history)
were generated from saved captures in ai-deploy scratch, session
ie027-history-CXVZz3Fp. R41 is an older stock reference control,
not a claim of current stock speculative qualification.

| Candidate | Dec 5 | Dec 9 direct | Dec 9 draft |
|---|---:|---:|---:|
| Stock direct R88 | **12/12** | 6/12 | 6/12 |
| Stock draft R41 | **12/12** | 6/12 | 6/12 |
| Invariant direct R63 | 6/12 | **12/12** | 12/12 |
| Invariant draft R63 | 6/12 | 12/12 | **12/12** |

Declare profile from the measured runtime configuration before scoring.
In qualification scratch set BIN to the current absolute benchmarks/bin
directory and OUT to a fresh private output directory. With Bash:

```bash
set -eu
for row in stock:direct:ie027-stockjoint-MEZiZbdN stock:draft:ie027-stockqkvz-QXhaMpn8 invariant:direct:ie027-jointaccept-l4RpfhaX invariant:draft:ie027-jointaccept-l4RpfhaX; do
  IFS=: read -r profile mode run <<< "$row"
  python3 "$BIN/check_qwen4_mtp_parity.py" history --profile "$profile" --mode "$mode" \
    --dec05 ie026-a07-target-only-LiFUNyfT/gate/archive-target-only.jsonl \
    --dec09-direct ie026-a07-target-only-LiFUNyfT/parity.jsonl \
    --dec09-draft ie026-a07-dflash3-gates-P975YYMT/parity.jsonl \
    --candidate "$run/$mode/witness.jsonl" --output "$OUT/$profile-$mode.json"
done
```

The history command checks all three pinned digests before grading.
It never chooses a reference by score. qwen4-history-cpu exercises
the selection matrix, corrupt cross-reference and incomplete candidate.

### R126 · Legacy compatibility by installed package

[Per-image commands, script hashes and hardware results](../../benchmarks/results/20261218-ie027/draw/compatibility-r126.json).
Run the two Python scripts in the CPU section from benchmarks/bin inside
each pinned image, offline, with the listed arguments. The two legacy
images passed original open-object normalization and all 12 Chat/Responses
compiler combinations each. R61 passed the native registry variant of
both checks. Equal PASS text does not imply identical internal assertions.
See R122 for where the native implementation enforces integer limits.

On ai-deploy, expose only PCI 0000:03:00.0 to the pinned d7a0a698dac8
legacy image under the experimental lease. Run the registered commands
for gdn-extreme-decay-native, gdn-extreme-decay-h24-native and
r4d-attention-native in order. Each passed all 12 cases on the installed
libr4d extension. Both GDN geometries met the independent FP64 criterion.
The previous experimental endpoint passed restoration smoke, HTTP 200
and streaming DONE. The lease was independently reacquired and released.

This preserves the legacy package as a separate tested path. The R72
and R87 failures remain in review-gates.json. Neither installing libr4d
in R61 nor redirecting the legacy imports to unrelated Qwen4 operators
would test the active implementation. See R86 for the active GPU checks.
No generic release pass, TP2 result from the one-card probes, or change
to the original mandatory history comparisons is implied.

### R127 · Reproduce the explicit formatting contract

Run `python3 tools/radiance.py qualify qwen4` to list both
`qwen4-raw-code-retrieval-live` and `qwen4-raw-code-retrieval-stream-live`.
They exercise the existing R118 caller option without modifying raw,
chat or JSON defaults. Preserve the separate plain control with
`--mode plain --length 8192` and report its original first-line verdict.
R118 supplied the physical evidence in split invocations. R127 ran the
11 CPU stream and format tests and checked the expanded plan only.
The R109 counts apply exclusively to the earlier registry.

### R128 · Decode-only graph capture

[Paired records](../../benchmarks/results/20261218-ie027/draw/decode-only-r128.json).
At 69d55cbc518e27974a2477682e75495c0a1edf9a reproduce R118 with
only the compilation config mode changed from FULL_AND_PIECEWISE
to FULL_DECODE_ONLY. Keep sizes 1/2/4/8. After the same four smoke
requests, save metrics and run only the first plain 8192 request.
Compare to the original R118 first request, before its regex checks.

The server reported FULL_DECODE_ONLY and omitted piecewise capture.
Both arms generated 191 smoke tokens in 64 rounds with 132 acceptances.
Smoke decode time summed to 2.575 s versus 1.698 s in R118. This
refutes elimination of the slow warning by skipping piecewise capture.
One start per configuration cannot estimate a causal slowdown or
frequency. See R-P91 for the smaller reported capture footprint.

The same raw input reproduced all 48 output IDs, including the unwanted
sentence, and finished by length. No change to the original score.
Retain FULL_AND_PIECEWISE. No timing-based retry or mixed-serving claim.
Original experimental service restored with smoke, HTTP 200 and stream DONE. Lease released.

### R129 and R130 · HSA registration

R65 logged eight queue-interception warnings despite the image's
ROCPROFILER_QUEUE_INTERPOSITION=0. Both R101 arms also had eight.
Apply [the existing workaround](../ROCM_IDLE_CPU.md) only inside the
candidate. R129 ie027-hsa-dq1YrXOL passed smoke but exited 1 before waves.
The application reader correctly rejected a different smoke script
(qwen4-amd-mxfp4-smoke instead of qwen4-dev). Its raw smoke sum of
2.177 seconds remains recorded without an application classification.
The wrapper restored the endpoint. No timing screen selected the rerun.

[Wave receipts](../../benchmarks/results/20261218-ie027/draw/hsa-waves-r130.json).
Repeat the initial cold phase of R65, including the original model alias
and smoke script. Add only HSA_TOOLS_DISABLE_REGISTER=1 to the service
environment before creation. The session used this inline. The equivalent
[override](../../upstream/vllm-qwen4-engram/compose.ie027-hsa.yml)
appends after joint. Verify with test_ie027_profile.py and docker inspect.
Omit and recreate to revert or profile. R130 omitted the unrelated
application reader and retained R65 wave checks against R29.

| Median of four warm measurements | R65 | R130 |
|---|---:|---:|
| C1 decode TPS | 199.64 | 211.58 |
| C1 aggregate including prefill | 125.30 | 131.75 |
| C1 TTFT seconds | 0.385 | 0.370 |
| C2 per-request decode TPS | 111.50 | 115.65 |
| C2 aggregate including prefill | 142.28 | 147.89 |
| C2 TTFT seconds | 0.604 | 0.585 |

All ten R130 waves including warmups matched historical token hashes
and finishes with required overlap. No preemption. Each C1 wave accepted
96/99, each C2 wave 192/198. Zero queue-interception warnings. R130
smoke summed to 1.516 seconds. The separate R129 result cautions against
assuming repeatability. Neither session measured idle CPU. Original
endpoint passed smoke, stream and HTTP 200. Lease released.

### R131 · HSA repeat and mixed requests

[Second cold start](../../benchmarks/results/20261218-ie027/draw/hsa-repeat-r131.json)
and [mixed comparison](../../benchmarks/results/20261218-ie027/draw/hsa-mixed-r131.json).
At bc64cc043a10e31cef0bf169f4871856770f4df6 repeat R130, then immediately
run the R65 replay and replay_summary.py against saved R62 direct.
Use the qualification script hashes in the receipts. No wide or restored
CPU phases in this session. The R65 comparison had those extra phases.
No application timing reader. Median C1 decode 211.09 TPS and C2
aggregate 147.87 TPS. All ten waves matched the R29 controls.

For each mixed arm hash the ordered JSON list of messages_sha256,
prompt_tokens, text_sha256, finish_reason and completion_tokens per
request with Python json.dumps(sort_keys=True). Both sets of 24 matched.
The existing direct comparison also passed for each mode, including
all eight client-overlapping pairs. Server samples recorded two active
and zero queued at peak. Both arms had zero preemptions and prefix hits.
Twelve responses per arm ended by length, so parity does not establish
answer completeness. The eight solo trials include the repeated solos.

| Mixed replay | R65 | R131 |
|---|---:|---:|
| Median solo decode TPS | 127.04 | 134.44 |
| Median solo TTFT ms | 192.50 | 87.80 |
| First request start to last finish, seconds | 51.04 | 46.47 |
| Aggregate TPS including prefill, 6236 tokens | 122.19 | 134.20 |
| Accepted / proposed | 3643 / 7797 | 3645 / 7791 |

Scheduling and prior requests differ. No inference of identical internal
draft trajectories or guarantee of a stable 150 TPS on ordinary requests.
The original endpoint passed restoration smoke, stream and HTTP 200.
The lease was independently checked free.

### R132 · Standard HSA panel and request 166

[Standard report](../../benchmarks/results/20261218-ie027/draw/hsa-standard-r132.json)
and [ordered comparison](../../benchmarks/results/20261218-ie027/draw/hsa-standard-match-r132.json).
Repeat R66 at 6f8c0374a05a5c4194524f9e5f30e7b84e6ba6f1 with only
HSA_TOOLS_DISABLE_REGISTER=1 added inline as in R130. Use session
ie027-hsastandard-QeiDXavy, report.py and the original receipt runner.
The profile, runner SHA and full config match R66. The smoke sum was
2.175 s. Zero queue-interception warnings. All 207 completed, zero
preemptions. Server accepted 50657/89664 proposals. Weighted single
decode fell from 152.37 to 94.85 TPS. Different starts prevent causal
attribution. The override does not prevent the slow regime.

| Submitted | Peak active | Peak queued | Aggregate TPS | TTFT median / p95 ms |
|---|---:|---:|---:|---:|
| 1 | 1 | 0 | 90.41 | 92 / 103 |
| 2 | 2 | 1 | 164.15 | 134 / 3606 |
| 4 | 2 | 2 | 183.27 | 4044 / 7240 |
| 8 | 2 | 6 | 187.40 | 11755 / 17367 |

For both runs read request-000001.json through request-000207.json in
order. Take the record values in matched_fields order, missing as null.
Hash the full list of lists with Python json.dumps(sort_keys=True).
Only request 166 (code-rust-long, submitted four) changed reasoning.
Both greedily generated 800 tokens and ended by length with no content.
Message hash 40911b4131e3b25c80d7bbc56ffcc8b854a921067892903243eacba7b860520a.
R66 reasoning f0388fa8a9fd3cc7cbe9d52e878a772ee8f01b38e66bda754f5643e3d72243ae.
R132 reasoning 04f4a2ccded36dadba98c72422732b5efa9a663aa80f6d4ce2b840b020f6c854.
Older standard runs retained counts only. No direct oracle for this
specific request yet. Preserve the discrepancy and isolate by replay
before considering adoption. The original endpoint passed smoke,
stream and HTTP 200. Lease released.

### R133 · Rust controls expose a second queued mismatch

[Paired receipts](../../benchmarks/results/20261218-ie027/draw/rust-r133.json).
Repeat R62 with four-core placement at eea3bdcd7f70854329f3648bfd04a41d0fbab1f6
and no HSA override. From the R62 replay preserve RNG states and runner
calls. Run request 166 solo, 160–171 under a four-place asyncio semaphore,
165 with 166, 164 with 166, repeat the queued set, then repeat solo.
Check every message hash against R66 and compare both channel hashes,
finish and token count with target-only and R66. Overlap intervals
are client first-token to finish, separate from server activity samples.

All twelve Rust observations matched R66, including the R132 neighbor
pairing. Both arms peaked at two active and two queued, no preemptions.
This does not exonerate the override or prove the exact R132 scheduling
was replayed. Both Rust answers remained capped without content.

Across all 30 positions per arm, 28 matched between modes. In both
queued sets request 163 (code-gen-medium) ended at 600 tokens in
both arms. Target-only returned reasoning alone. DFlash2 returned
reasoning and content matching R66. Retain both as a live parity failure
until isolated. Endpoint restored with smoke, HTTP 200 and stream DONE,
lease released. Session ie027-rust-OYj0u3Rv.

### R134 · Code generation changes before parsing

[Receipts](../../benchmarks/results/20261218-ie027/draw/codegen-r134.json)
and [replay files](../../benchmarks/results/20261218-ie027/draw/codegen/).
Use R133 settings on both arms. Apply client.patch to a scratch copy
of BetterBench client.py (c7b6991622caf5e8c1c28064c37947baab0000f866df1999a86c10661f709d6e)
named wire_client.py beside replay.py. No benchmark installation change.
The only extra request field is return_token_ids on code-gen-medium.
Keep focus.jsonl private in each arm. Run compare.py from the session
root using the R62 receipt runner. Session ie027-codegen-OzfXDYPD.
A staging syntax error stopped initial preflight before any GPU launch.

All six target-only responses and DFlash2 solo, repeat solo and paired
with 161 matched the same 600 generated IDs. DFlash2 paired with 162
and both four-submission queue replays (160–165) agreed with each
other and first changed at zero-based generated token 406, ID 11 to
1892. Those three cases had the R133 draft channel hashes. Both modes
hit the 600-token cap. All other peer channel hashes matched between
arms. The difference precedes output parsing and occurs with the HSA
override absent. Client overlap alone cannot prove the exact verification
batch shape. Next compare the token margin at 406 with the same history,
preserving these unobserved controls. Do not change the grader or caps.

No preemptions, two active at peak. Control endpoint restored and
verified by smoke, stream DONE and HTTP 200. Lease released.

### R135 · Greedy score crossover before parsing

[Score receipts](../../benchmarks/results/20261218-ie027/draw/codegen-margin-r135.json).
At 0cf09a053638aae3c94332477be78e6525a5be8e apply
[margin.patch](../../benchmarks/results/20261218-ie027/draw/codegen/margin.patch)
with patch -p1 in the R134 scratch client copy. Run only the draft arm
and use [margin.py](../../benchmarks/results/20261218-ie027/draw/codegen/margin.py)
in the session directory. Preserve the private R134 ID sequences for
comparison. Session ie027-margin-oDpnz4EN.

All eight focal ID sequences matched their R134 solo or paired controls,
including four with top-five scores enabled, bracketed by four without.
Both scored repetitions in each mode agreed through index 406. Same
406 preceding IDs. Reported scores differ at indices 107, 276 and
364–406. At 107 the top-five IDs agree with changes below 0.000001 in
log probability. At 276 the top-two gap changes from 0.375 to 0.250.
At 364 both modes still choose the same token. At 406 the top two swap.

| Mode | ID 11 log probability | ID 1892 log probability | Selected |
|---|---:|---:|---:|
| Solo | -1.36731 | -1.61731 | 11 |
| With request 162 | -1.85512 | -1.35512 | 1892 |

Both greedy choices agree with the reported winner. No evidence of
a tie or incorrect selection from those scores. The stream chunk ends
differ even between paired repeats with identical scores, so do not
infer verifier row placement from the wire. Focus on native target
execution around the sustained difference, including the preceding
matched history. The original endpoint passed restoration smoke, stream
DONE and HTTP 200. Lease released.

### R136 · Native verification rows

[Rank-local hashes and raw pair scores](../../benchmarks/results/20261218-ie027/draw/head-r136.json).
Repeat R135 at 315d9e79e05fb25b7c0f25ae7a6ec2dbb470e670 with
[adapt.py](../../benchmarks/results/20261218-ie027/draw/codegen/adapt.py)
in a fresh copy of the draft inputs. Copy the repository A02 peer_head.py,
not the older scratch version without auxiliary support (rejected before
launch). Extract installed GPU model_runner.py as runner.orig. The only
source drift is the R24 mixed4 context at model execution. Run adapt.py
and python3 peer_head.py runner.orig. Mount the generated runner and
peer_head.py read-only into the GPU worker package, and a private writable
trace directory at /ie027-trace. Pipe rank0.jsonl and rank1.jsonl into
[assess_head.py](../../benchmarks/results/20261218-ie027/draw/codegen/assess_head.py)
from ie027-head-FmZFSliL. The observer stays out of serving images.

All twelve channel receipts and eight focal token sequences matched
R135. The four score traces matched through index 406. Prompt lengths
79 and 111 identify the owners within this fixed panel. At position
441 the five auxiliary hashes (configured layers 20/24/28/32/36)
and final hidden hash match, while full vocabulary hashes differ.
At position 442 (output 364), all six hashes differ on both ranks.
Solo used row 3 of 4, paired used rows 7 and 3 of 8 across repeats.
All four consumed IDs of that verification group matched the accepted
history. The hidden-state change precedes vocabulary projection.
This does not locate the earliest differing operation.

At position 484 only the row consuming committed token 52992 is relevant.
Other speculative visits to this position do not share its history.
Raw scores for IDs 11 and 1892 were 22.125 and 21.875 solo, 21.375 and
21.875 paired on both ranks. This reproduces the wire margins exactly.
Endpoint restored, smoke, HTTP 200, stream and lease checks passed.

### IE-027-R138 — Grouped observer efficiency checkpoint

Under benchmarks/results/20261218-ie027/draw see efficiency-r138.json for
monotonic stamps and sites-r138.json for the accepted-row digest receipt.
Use the R136 draft scratch layout, copy admission/landmarks/prepare.py as
landmarks.orig, retain model.orig and runner.orig, and run codegen/sites.py
once on the adapted R136 peer_head.py and compose file. Bind generated
modules read-only into the pinned image. Run codegen/offline_sites.py in
the CPU sandbox with scratch mounted at /probe (mock architecture for
imports only). Nine existing peer tests and the axis/ownership fixture passed.
An unmocked CPU model import required ROCm discovery. Both real ranks ran.

Inside the guarded session after smoke, run R135 replay.py into
draft/unmarked/receipts then R136 replay.py into draft/receipts using
the same standard25 history. Feed both rank JSONL traces to
codegen/assess_sites.py from the session root. Feed session-timing.tsv
files prefixed individually with “R<number> <scratch-name>” lines in
R133–138 order to codegen/efficiency.py. R137 start is incomplete.

R135+136 took 633.66 s separately. R138 took 355.34 s with recording
disabled then enabled in one instrumented graph. This saves one start
and one restoration for compatible observations. Retain clean starts for
true uninstrumented controls, package changes and startup variance.
All 12 receipts per panel matched, including eight focal ID sequences
and available scores through index 406. No repair or serving speed claim.
Supervisor exit 0, original d08e2271326f restored, smoke passed, HTTP 200,
four stream chunks including two content and one finish event, lock free.

### IE-027 R139–140 · concurrent scalar expert gate

Under benchmarks/results/20261218-ie027/draw/codegen apply expert_hooks.py
after sites.py with package/pairgeom/joint/mlp27/prepare.py as mlp27.orig.
Run the R138 scored panel, then unmarked reverse 163/162, alternate
164/163 and 163/164, reverse again. Feed both ranks to assess_experts.py.
See experts-r139.json. At position 442 the first sampled difference is
layer 2 MLP output with equal input. Both peer slots and ranks show the
scalar gate, shared and combined outputs differing. Router, shared
gate/up and down matched. The combined hook cannot isolate routed output.

R140 removed all probes and applied gate8.py to R61 layers/utils.py
in fresh scratch, bound read-only over the installed module. Run
check_gate8.py there. The existing opt-in RDNA4 BF16 GROUP4 eight-row
dispatch now also splits K2048 N1 into two stock four-row operations.
This is experimental, with no change to other small widths or defaults.
Run compare_gate8.py from each session root. See gate8-control.json
and gate8-r140.json. All eight concurrent failures cleared, including
both orders and an alternate peer. All 20 responses matched R134 direct
text hashes, lengths and finish. The eight recorded target sequences
matched the old 600-token solo IDs. Both panels had real overlap.
No independent throughput or integrated release claim.

### IE-027 R141 · Matched serving regression and candidate packaging

[Paired receipts](../../benchmarks/results/20261218-ie027/draw/matched-r141.json)
from ie027-regression-gfDH4lIQ. Start with R134 two-mode scratch,
apply the read-only R140 module in both lanes. Copy R62 replay.py
as previous.py. Run draw/codegen/plan_panel.py once in scratch before
hashing inputs. Preflight both clients against R134's standard25 history,
then use the same guarded supervisor. Run codegen/compare_panel.py from
scratch with the receipt helper on the import path after both arms.

All 48 primary responses in each mode matched across modes on complete
reasoning and content hashes, token counts and finish reasons. Both queued
waves, held-out 184–191, alternate peers and repeats included. All 24
prior responses matched R62 direct and each other. All 14 explicit pairs
per arm overlapped. Two running and two waiting observed, zero preemptions.
18,483/32,673 proposals accepted. Draft smoke decode 2.474 s warned.
Both modes reached length with reasoning only on 163 and 166. Each arm
had 27/72 responses with content and 16/72 stop finishes. These are
capped parity probes. Do not treat them as completed applications.
Supervisor exit zero, d08e2271326f restored with smoke and stream,
health 200 and lock independently reacquired.

From upstream/vllm-qwen4-engram/ie027/mixed_qsa use docker build
--network none --pull=false -f Dockerfile.gate8 with build arg
BASE=radiance-local:ie027-joint-4e5b89b after verifying R61 SHA.
Local research image sha256:9499a4711677b7c06388440988c911d4bda0511ec5f6881e800b2d3f6294ccd4
returned installed utils.py SHA-256
9ecd284521f94eba96da42bb836541cc9f507a3a85afcab94cc626490ea06025,
byte-identical to R140–141. R141 used a bind mount, not this derivative.

### IE-027 R142 · First packaged scalar-gate standard run

[Standard results](../../benchmarks/results/20261218-ie027/draw/standard-r142.json)
and [response comparison](../../benchmarks/results/20261218-ie027/draw/standard-r142-match.json).
Repeat R66 with only the R141 derivative image. Session
ie027-standard8-wcSJd1Fu, profile and runner unchanged. Run report.py
on the session and draw/codegen/compare_standard.py with R142, R66,
R132 draft directories in that order. Weighted decode 91.83 TPS,
aggregate at submitted 1/2/4/8 of 86.54/152.71/170.40/175.11 TPS.
Maximum active two, six queued, zero preemptions. All 207 requests
completed at transport level. Accepted 50705/89517 proposals. R66 text
hashes differed at 154, 163, 201 and 206. R132 additionally differed
at 166. All lengths and finish reasons matched. R142 request 201
reached length without content where R66 had content. Preserve this
difference pending the target-only comparison.

[Clock comparison](../../benchmarks/results/20261218-ie027/draw/clocks-r142.json).
Run codegen/decode_clocks.py with R66, R132 and R142 draft directories.
During single-request decode including warmups, sampled median power
was 207/209 W in R66, 184/170 W in R132 and 182/171 W in R142. All
samples reported 32 GT/s x8. Median GPU clocks were at least 3343 MHz
on both devices across starts. Neither this correlation nor the slow
smoke (2.187 seconds) identifies a cause. R142 restored d08e2271326f,
exit zero, smoke, HTTP 200, stream and independent lease check passed.

### IE-027 R143–144 · Packaged target-only standard comparison

R143 ie027-target8-iojy8M77 stopped after readiness, before smoke
or scoring. The historical supervisor expected automatic block 2112
for direct while the explicit aligned profile logged 2176. R144
ie027-aligned8-dgdnbxfi retains R141's exact 2176 log assertion.
Repeat R142 with R141 direct compose (remove the utils bind as in
R142), direct container name, no speculative config or target draw.
Use direct paths in the runner and report and omit speculative-only
counter keys. Both sessions restored d08e2271326f with successful
smoke, HTTP 200, streaming and lock release. R143 exited 1, R144 0.

[Report](../../benchmarks/results/20261218-ie027/draw/standard-r144.json)
and [comparison](../../benchmarks/results/20261218-ie027/draw/standard-r144-match.json).
Run compare_standard.py with R144 direct, R142 draft, R66 draft.
All 207 prompt identities, token counts and finish reasons matched.
205 text-hash pairs matched. At submitted concurrency two, 147
(json-schema-medium) changed content with equal reasoning and 154
(prose-story-long) changed reasoning only. Both hit length in both modes.
163, 166, 201 and 206 matched, including the absence of visible content
on 201. No inference about which path is correct without solo controls.
Target weighted decode 77.82 TPS vs draft 91.83 (1.18x). Aggregate
75.90/115.06/124.13/126.39 at 1/2/4/8 submitted. Zero preemptions.
This is one pair of starts, below the required sustained performance.

### IE-027 R145–146 · Mixed verification and arriving prompts

[Target and draft](../../benchmarks/results/20261218-ie027/draw/witness-r145.json)
and [control and candidate](../../benchmarks/results/20261218-ie027/draw/witness-r146.json).
For ie027-witness-GRQLWcaT use R141 with packaged R142 image, no
module binds and omit previous.py. Apply draw/codegen/witness.py to
the R141 replay and client. Use the usual preflight, both modes and
assess_witness.py. Direct 147 and 154 matched their solo IDs across
all ten focal traces. Draft differed only on 147 in the 144–149
wave at zero-based token 43, reproducing R142 content. Request 154
remains unresolved. A shortened wave did not reproduce R142.

For ie027-mixedgate-QW7OnLdJ use two R145 draft configurations
(control then candidate) and apply mixed_gate.py on the R145 client
directory with the R140 utils.py. Run check_mixed_gate.py and bind
utils.py only on candidate. Both arms use the expanded replay. Analyze
with assess_witness.py --mixed. The scalar K2048 N1 owner split now
includes width four with a prefill tail. The existing width-one and
joint-prompt rules are preserved. Experimental candidate hash
dec40f32b87d7ddb3f5b07bb160355d905640e50b607f8a1fa31424e7c302505.
Control had three token-43 discrepancies on 147 (two delayed admissions,
one wave). The candidate matched direct solo IDs on all 16 focal traces.
Only those three responses changed among 34. TP0 logged width four
at 90 and 68 total rows. No mechanism claim for 154. Both sessions
exited zero, d08e2271326f restored with smoke, HTTP 200, stream and
independent lease checks.

### R147 · Full concurrency-two sequence

[Evidence](../../benchmarks/results/20261218-ie027/draw/witness-r147.json)
in ie027-wave8-6BNo1mJ0. Repeat R146 after applying codegen/wave.py
to replay.py in scratch. Compare with assess_witness.py --wave.
The 24-request sequence changed only request 147 between arms, restoring
direct parity at token 43. Both arms differed from R144 at 142 on
reasoning (800 tokens, length). Both matched R144 at 154 including four
staggered trials with 153 and 155, so the R142 discrepancy remains open.
R147 control and candidate are both speculative. This is evidence of
a schedule-sensitive comparison gap, not proof of a new regression from
the gate change. Exit zero, d08e2271326f restored, HTTP 200, smoke,
stream and independent lock check passed.

### R148–149 · Solo versus late admission in target-only execution

[Offsets](../../benchmarks/results/20261218-ie027/draw/witness-r148.json)
and [scalar comparison](../../benchmarks/results/20261218-ie027/draw/witness-r149.json).
In ie027-offset-fPwzQ9oO use R145 lane configurations with the R146
candidate utils.py bound on both. Apply codegen/offsets.py to the
R147 client. Compare with assess_witness.py --offsets. The 142 solo
ID sequence (reasoning hash 070d7131 prefix) agrees with R147 but
differs from both earlier standard runs. Joint submission on direct
reproduced the other sequence (8800ba63) at index 6. DFlash2 matched
all 13 focal traces against solo. HTTP order does not establish server
order. Direct logged width one and 91 total rows.

For ie027-scalar1-ro4f3K4J use two copies of R148 direct, retaining
the existing module on control. Apply scalar.py on R148 replay and
utils.py, binding changed utils only in candidate. Run check_scalar.py
in candidate scratch, then assess_witness.py --scalar from session root.
Three delayed entries of 142 behind two distinct peers differed at
token 6 in control. All 12 focal traces in candidate matched the R148
solo IDs. Only those three of 20 responses changed. TP0 logged width
one with totals 91, 118, 65 and 90. This completes the mixed scalar
guard for both eligible decode widths. Original request 154 remains
unresolved. Both sessions restored d08e2271326f with exit zero, smoke,
HTTP 200, stream and lease verification.

R150 packaging uses mixed_qsa/Dockerfile.mixed_gate with local BASE
radiance-local:ie027-gate8-b7ff9ae pinned to R141, network none and
pull disabled. Image sha256:261e427d618b8ec7315b0818110f734b84d53b92bc50db37e3430e21863f21a6
returned installed utils.py digest
5053489c250f2db64d4a6c00b9a691c6897bf2ee9bebb1449525182a3ed28ac0,
identical to the tested candidate. Research image only.

### R150 packaged mixed gate and performance stability

Run the unchanged R66 standard panel against the packaged R149 image
above (ie027-fullgate-OZyVzdNZ/draft). See draw/standard-r150.json
and standard-r150-match.json. All 207 requests completed without
preemption. Weighted decode was 151.32 tokens/s on this launch.
Aggregate C1/2/4/8 was 140.67/153.95/170.19/171.78 tokens/s, with
at most two active requests and six queued. Of 89,661 proposed tokens,
50,658 were accepted. Only 142 differed from R144 direct. Compared
with R142 draft, 142, 147 and 154 changed to match the isolated outputs.
This does not imply stability across all possible peer schedules.

From the scratch parent run python3 draw/codegen/steady.py with the
four session names in steady-r150.json as arguments, in order. Adjacent
0.8–1.2 s windows with stable endpoint occupancy and unchanged queue
admission count show median proposals per active request per second
of 164/101/98/164 for one active request across R66/132/142/150.
With two active they were 104/107/104/104. The slowdown concentrates
in single-request execution. These samples cannot identify the kernel
or guarantee a fast restart. Keep all starts in the evidence.

After standard measurements run run_qwen4_retrieval_gate.py at length
8192 in plain, chat and regex configurations (retrieval-r150.jsonl).
Plain repeated R118's 48 IDs, including the correct code but failing
first-line formatting and stopping at length. Chat and constrained
output passed. Neither replaces the plain gate.

### R151 matched target-only control

ie027-fulltarget-fjW3XLLW/direct ran the same packaged standard
panel without speculation or target draw, with block size 2176.
Run draw/codegen/compare_standard.py from scratch with the three
lane paths in standard-r151-match.json in listed order. All 207
checksummed records agree with R150 on message hash, prompt ID,
prompt count, output hashes, completion count and finish. Only 142
changed from R144 direct. Target-only measured 78.08 tokens/s with
zero preemptions, giving 1.94x paired weighted decode speedup.
Only 40 of 96 concurrency records have content and 85 ended at length.
This is parity under bounded generation, not application quality.
All three retrieval records agree except elapsed time. Both modes
still fail plain formatting. See standard-r151.json and retrieval-r151.jsonl.
Both runs exited zero and restored d08e2271326f with smoke, streaming, HTTP 200 and free lease.

### R152 integrated paired checks

[Receipts](../../benchmarks/results/20261218-ie027/draw/integrated-r152)
for ie027-integrated-h7dOT2OJ. Use the R151 direct and R150 draft
compose profiles in sequence with the R63 joint panel and four-core
override. Reproduce the R125 history loop with invariant direct and
draft for this session. Run check_order.py on panel-direct and
panel-draft, with parameter pointing to each lane's five order folders.

Each mode matched 12/12 on both December 9 captures, 6/12 on December 5,
passed the natural order comparisons and 30/30 tool-schema attempts.
DFlash2 passed 40/40 client-tool, 40/40 open-object, alternating
whitespace and 3/3 GDN resume cases. Both modes produced identical IDs
for each retrieval input. Chat passed both lengths. Plain 32512 passed,
plain 8192 failed first-line formatting in both. Session exit zero
indicates clean orchestration, not a release pass. Restoration took
73.33 seconds. Original d08e2271326f passed smoke, streaming and HTTP
200, and the exclusive lease was independently reacquired and released.

### R153–154 fresh owner workload on the R150 image

[Matched results](../../benchmarks/results/20261218-ie027/draw/owner-r154.json).
Run the R152 profiles separately with the archived qwen4-dev served
name and corresponding smoke name. Sessions ie027-suite-wcIKjc7H
(direct) and ie027-suite-BdgJns9F (draft) used the same 1500 s guard,
one client per mode and 1090 s client wait. From CPU-only private
workspaces repeat R70 depth, R79 EF, R80 Razor and R81 application
in that order. Preserve original sampling, high reasoning, prompts,
contracts and grader isolation. The clients used ai-deploy via loopback
SSH forwarding. No workstation inference.

From draw, run python3 -B compare_owner_replay.py with the absolute
Experiments/ie027-r153-TEcncaZw prefix. The private sibling suffixes
are -depth-direct and -depth-draft (results.jsonl), -ef and -razor
(MODE.jsonl), and -app (MODE/application-results.jsonl).
Verify owner_quality.py still reproduces owner-quality.json first.
The four original runners checked scope and fixture order. Depth and
EF were graded fresh. Razor and application reuse prior verdicts only
for identical answers, prompt lengths and finishes at each fixed index.
No new SDK execution for application. All 42 answers matched R113
for each arm. Both score 37/42. No claim of reasoning-token equality.

Each generated 50,704 tokens. Client request sums including prefill
and transport were 670.10 s direct and 680.98 s draft (0.984x).
This launch lost the R113 speedup. Do not extrapolate R150's standard
151.32 TPS to sustained coding performance. Draft server counters
including smoke showed 29,876 accepted of 63,099 proposals.
Zero preemptions on either arm. Both exited zero, restored d08e2271326f,
passed smoke, stream and health, and released the lease.

### R155 private capture pool rejected

[Matched evidence and diagnostic source](../../benchmarks/results/20261218-ie027/draw/pool-r155).
Session ie027-capture-Jw8Zun7C. On the R152 draft image extract
vllm/v1/worker/gpu/cudagraph_utils.py, run isolate.py beside it and
bind isolated.py read-only at the original path in private lanes only.
No hot path changes after capture. This diagnostic assumes explicit
KV bytes, no sleep mode and no capture memory profiling. Do not ship.

Run R152 smoke and R125 invariant draft history before each timing
panel, requiring both rank markers for private. Use run_serving_capacity.py
with 2048 input, 256 output, concurrency 1 then 2, fresh salt per wave,
warm plus three measured. Run summarize.py from session root.
All four starts pass binding history. All corresponding prompt/output
hash pairs match. Each C1 wave accepted 192 proposals and C2 accepted
384. No preemptions. Median measured rates in execution order follow.

| Pool | C1 decode TPS | C2 aggregate TPS including prefill |
| --- | ---: | ---: |
| Shared | 124.88 | 188.07 |
| Private | 203.32 | 186.97 |
| Private | 124.88 | 187.54 |
| Shared | 205.08 | 184.67 |

Separating the four-token target pool fails to stabilize single-active
performance. The draft and two-request paths retained their pools.
The two shared launches show opposite speed despite the same unordered
0.61/0.67 GiB footprint. These high-acceptance short requests do not
measure standard throughput. Original d08e2271326f restored with exit
zero, smoke, HTTP 200, stream and independent lease verification.

### R156 graph template comparison

[Diagnostic, hashes and wave-level results](../../benchmarks/results/20261218-ie027/draw/topology-r156).
Repeat R155 shared-pool controls in ie027-topology-sGYPWCcc as first
and second. Use patch.py instead of isolate.py and bind observe.py at
the same module. The installed torch graph capture-end hook exposes
the live pre-instantiation template. Use the installed HIP API with
flag 4 (kernel node parameters), with no replay hook. After each stop
copy /tmp/ie027-RANK-N.dot from the stopped container to its session
lane for ranks 0/1 and N 4/8. Run summarize.py from session root.
Raw exports stay in private scratch.

History passed in both starts. All eight corresponding waves matched
prompt/output hashes and proposed/accepted counts. Median C1 measured
decode was 123.83 vs 212.14 TPS. Capture reported 0.61 GiB on both
ranks vs 0.67 on both. Both speeds therefore occur with the observer.
For each size the four DOT files were byte-identical across ranks
and launches. N4 had 1688 nodes and 1767 edges, N8 had 2660 nodes
and 2739 edges. Each contained 71 device copies. N4 had 30 at 8192
bytes and 41 at 16384, N8 twice those sizes.

Visible graph topology, kernel labels and launch geometry do not
explain this split. The export does not establish equal buffer
placement, kernel arguments, executable scheduling or transfer path.
Zero preemptions. Supervisor returned zero and restored d08e2271326f
with smoke, stream, health and free lease verified.

### R157 redundant collective edges rejected as the cause

[Experiment and results](../../benchmarks/results/20261218-ie027/draw/chain-r157).
R156 N4 and N8 each have a complete serial path and 80 additional
edges between successive RCCL nodes. Test whether those extra edges
are necessary for the N4 slowdown. In ie027-chain-FLJuYL0B run
test_chain.py against the archived N4 template and six invalid DAG
controls. Repeat the R156 procedure with this patch.py and chain.py.
Only the pinned N4 template is eligible. Before instantiation require
a unique topological ordering and every adjacent edge. Remove only
the 80 transitive dependencies via hipGraphRemoveDependencies and
verify the entire remaining edge set and unchanged node descriptions.
N8 remains unchanged. Run summarize.py with R156 available as a sibling.

Both ranks verified the 1687-edge result on both launches. The same
reduced graph reproduced **204.86 and 123.74** median C1 decode TPS.
All corresponding C1/C2 prompt and output hashes and proposal and
acceptance counts matched both R156 controls. Both launches passed
December 9 history. No preemptions. Exit zero, d08e2271326f smoke,
stream, HTTP health and lock release verified. Keep this experiment
out of serving. The extra edges are unnecessary for the slowdown.

### R158–160 rank-local replay timing

Use the R156 procedure and [R158 patch and summarizer](../../benchmarks/results/20261218-ie027/draw/segments-r158)
with markers.py from R158 for ie027-segments-6m64Gcgh or
[R159](../../benchmarks/results/20261218-ie027/draw/segments-r159)
for ie027-granular-rkTNmO52 and [R160](../../benchmarks/results/20261218-ie027/draw/segments-r160)
ie027-granular-ttBpA3QB. Check the exact original N4 digest. Retain all
dependencies, add event records after selected nodes and before their
immediate successors, and verify the new edges. Read completed events
before every eighth replay without a stream barrier. Logs cover the whole
session including history, not just capacity waves. Events perturb execution.
The reports include the original template hashes before inserting events.
All waves matched R156 hashes and acceptance counts. All six launches passed
history and all three sessions restored d08e2271326f, smoke, stream,
health and free lease with exit zero.

R158 saw two slow launches with roughly 3.1 ms per ten collectives
and intervening operations. R159 saw two fast launches with finer
markers. The identical R159 observer in R160 observed both regimes
(125.33 and 201.45 median short C1 decode TPS). The interval between
first and last collective markers measured 25.02 vs 13.28 ms on TP0.
The sampled middle block separates the ranks. Median microseconds follow.

| N4 nodes, inclusive | Slow TP0 | Slow TP1 | Fast TP0 | Fast TP1 |
| --- | ---: | ---: | ---: | ---: |
| 847–851 HC | 34 | 68 | 35 | 35 |
| 852 copy | 7 | 29 | 7 | 7 |
| 853–863 through GDN | 87 | 168 | 87 | 88 |
| 868 collective | 229 | 35 | 26 | 25 |
| 869–882 through routing | 68 | 166 | 69 | 69 |
| 887 collective | 184 | 35 | 24 | 24 |

The faster-computing rank spends longer inside the collective interval.
A collective-only explanation misses delays in several noncollective
regions on TP1. This does not distinguish queue dispatch, waits, memory
placement or device execution. The same slow-start TP1 also recorded
fast intervals at step 688. No permanent device defect is established.
Preserve this as a diagnostic only. Do not enable graph markers in serving.

### R161–162 disable dynamic HIP queue assignment in the candidate only

The installed libamdhip64.so.7 resolves to libamdhip64.so.7.16.26402-4baa067054.
The matching [CLR queue settings](https://github.com/ROCm/rocm-systems/blob/4baa0670543683461635633d59c1f665c82a9fd8/projects/clr/rocclr/device/rocm/rocsettings.cpp#L80)
read DEBUG_HIP_DYNAMIC_QUEUES. Mode 0 removes the mode 1 depth heuristic
on [queue reuse](https://github.com/ROCm/rocm-systems/blob/4baa0670543683461635633d59c1f665c82a9fd8/projects/clr/rocclr/device/rocm/rocdevice.cpp#L3371-L3413)
and inhibits [idle queue release](https://github.com/ROCm/rocm-systems/blob/4baa0670543683461635633d59c1f665c82a9fd8/projects/clr/rocclr/device/rocm/rocvirtual.cpp#L2755-L2780).
Pinned graph queues already bypass that release. This is a process-wide
runtime setting. We have not observed queue IDs or proved the cause.
The [graph kernarg allocator](https://github.com/ROCm/rocm-systems/blob/4baa0670543683461635633d59c1f665c82a9fd8/projects/clr/hipamd/src/hip_graph_internal.cpp#L3422-L3442)
selects by large BAR. Both cards exposed 34208743424 bytes of visible
and total VRAM. No BIOS or driver adjustment.

For ie027-staticq-8cPKhEg4 repeat the R160 diagnostic with only
DEBUG_HIP_DYNAMIC_QUEUES="0" in both experimental containers. Verify
the rendered environment and both container configurations. R158
summarizer, R159 markers. [R161 receipts](../../benchmarks/results/20261218-ie027/draw/segments-r161).
Median short C1 204.98/204.90 decode TPS. N4 measured spans 13.23/13.31 ms
on rank zero, 13.23/13.28 on rank one. Both ranks reported 0.61 GiB
capture on each start. History and corresponding R156 wave IDs,
proposal counts and acceptance matched. No preemptions.

For ie027-queuestandard-DelGPNfi add only that environment setting to
R150 draft with no observer. [R162 standard](../../benchmarks/results/20261218-ie027/draw/standard-r162.json)
reached 152.94 weighted decode TPS. All 207 records matched R151 and
R150 on the six comparison fields. Accepted 50674/89619 proposals.
Median proposed tokens per second per active sequence 164.32 at C1
and 104.16 at two active. The same plain failure persisted at 8192.
Both sessions exited zero, restored d08e2271326f, verified smoke,
streaming, health and lease release. This is not proof of stability.

### R163 fresh start and paired long prompts

For ie027-queueconfirm-B9N3HqL0 repeat R162 with a fresh Compose project.
Use the R113 Compose list, append compose.ie027-queue.yml after joint,
omit HSA and use the R150 measured name qwen4-amd-mxfp4-smoke.
test_ie027_profile.py checks the actual normalized R162 service
fingerprint and permits only the image and queue flag differences from
joint. To return to R150 remove the queue flag but retain the R150
image ID. Removing the overlay entirely returns to R61.

[Standard run](../../benchmarks/results/20261218-ie027/draw/standard-r163.json)
and [comparisons](../../benchmarks/results/20261218-ie027/draw/standard-r163-match.json).
Weighted decode 153.10 TPS. Accepted 50679/89601 draft tokens.
All 207 records matched R151 direct and R162 on the six fields.
Both standard starts had zero preemptions, sampled peaks 17.22 GiB
per GPU and junction maxima 81/82 C. Both had 40/96 concurrency
requests with visible content and 85/96 length finishes. Both repeated
the unchanged R118 raw failure. No assurance of full answer completion.

| Submitted | Peak active | R162 / R163 aggregate TPS | R162 / R163 p95 TTFT seconds |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 141.55 / 140.87 | 0.19 / 0.19 |
| 2 | 2 | 153.46 / 154.67 | 4.15 / 4.26 |
| 4 | 2 | 171.06 / 170.81 | 8.75 / 7.75 |
| 8 | 2 | 173.21 / 173.23 | 19.03 / 18.80 |

After standard and retrieval, repeat the four R68 capacity pairs
with fresh salts. [Per-pair receipts](../../benchmarks/results/20261218-ie027/draw/long-r163).
Both requests in each pair consumed their full context including
256 output tokens. The 65536 pair reached 14.23 aggregate TPS. Three
131072 pairs reached 6.65–6.82 aggregate TPS with peak active two,
zero preemptions and slower TTFT 72.90–74.39 s. Both output streams
were open together only 1.50–1.58 s per 131072 pair. This tests
capacity, not long-form quality. Exit zero. Verified original endpoint
d08e2271326f, smoke, stream, HTTP health and lock release.

### R164 queue profile on the December owner workload

[42 tasks](../../benchmarks/results/20261218-ie027/draw/owner-r164.json)
and [changed answer grade](../../benchmarks/results/20261218-ie027/draw/changed-r164.json).
Repeat R154 with the R163 queue flag in ie027-queuesuite-a8Oj7Nnd.
Same 50,704 completion tokens. Request time fell from R154's 680.98 s
to 424.94 s. The saved R153 target used the original queue policy and
took 670.10 s (1.577× ratio). This comparison includes a runtime setting
difference. The server accepted 29,634 of 63,825 proposals including
smoke, with zero preemptions.

Both scored 37/42 with the same five failures. Only 41/42 matched
response and finish exactly. Application index 14 (async-bounded-map)
changed during unfinished reasoning. Both stopped at the 8,192 token
limit. The owner runner saved text, so a token divergence location
requires a separate replay. Preserve the exact mismatch regardless
of grade. No attribution to speculation or queue policy yet.

Grade only changed application answers in the R113 private grading
workspace. Stage the new application records and contracts under
r164. Use the same isolated SDK and prepared restore, private temporary
directory and PATH as R113. Run `python3 -B grade_changed.py r164`
once on fresh inputs. Keep exclusive *.private grader output there.
From draw run `python3 -B compare_owner_replay.py DIRECT DRAFT changed-r164.json`
with absolute Experiments prefixes ie027-r153-TEcncaZw and
ie027-r164-SOlDhJAo. No grade reuse for changed text. Depth and EF
were freshly graded. Reuse Razor and remaining application verdicts
only on exact answers. The checker rejected missing, duplicate and
misbound grades, image or contract changes and error status.
Experimental session exited zero and restored d08e2271326f with smoke,
streaming, HTTP health and lock release verified.

### R165 integrated queue checks with matched application capture

[Paired results](../../benchmarks/results/20261218-ie027/draw/integrated-r165/paired.json)
and [gate receipts](../../benchmarks/results/20261218-ie027/draw/integrated-r165).
Session ie027-queueintegrated-mtwQ2GK0 repeats R152 with the R163
queue flag on both modes. After each historical capture run replay.py
with the private R82 prompt-14.json and the lane's app14.json output.
Use MODEL_NAME=qwen4-amd-mxfp4-smoke. For the recorded app14.py hash
append one blank line to replay.py. The model alias differs from the
owner client. Run summarize.py with R82 boundary-14.json, direct/app14.json
and draft/app14.json. No private bodies or token sequences published.

Direct took 106.42 s. DFlash2 took 70.46 s and exactly reproduced R82,
including the original answer observed on R153. The direct trace changed
at zero-based output index 2823. Both reached length without a thinking
closer. This reproduces a sampled mismatch but does not establish the
cause of R164's distinct answer. The initial difference from the historical
text occurred at character 13629 for R165 direct and 13708 for R164
draft. No score assigned to these diagnostic replays.

Each lane matched both December 9 references 12/12 and December 5
6/12. Order comparisons passed. Tool schema 30/30 in each. DFlash2
client and open-object tools each passed 40/40, alternating whitespace
passed, and 3/3 GDN cases resumed 4352 tokens. Retrieval IDs matched
R152 across both modes. Chat passed both, plain 32512 passed first
line only, plain 8192 failed. No preemptions. DFlash2 accepted
20668/39885 proposals including diagnostic traffic. Session exited
zero, restored d08e2271326f with smoke, stream DONE, HTTP 200 and
free lease. No deployment change.

### R166 within-mode variation on the owner case

[Summary and diagnostic](../../benchmarks/results/20261218-ie027/draw/scores-r166).
Repeat R165 through the historical and application checks in each
lane, then run observe.py app LANE/scores-0.json and again for
scores-1.json. Run observe.py raw LANE into LANE/raw.jsonl, keeping
the gate's exit 1. Use the R165 app14.py and prompt, the existing
benchmarks/bin/run_qwen4_retrieval_gate.py and the same served name.
Run analyze.py with the previous R165 session directory as argument.
Private score and ID arrays stay on ai-deploy. Analysis compares
top-five raw log probabilities only up to and including the first
changed ID, before any history difference can affect a later row.

Both full 8192-token runs matched R82. With a 3072 cap and logprobs=5
the first repeat matched that prefix, the second matched R165 direct
instead in each mode. All three corresponding direct/draft ID pairs
agreed. Within **each** mode the first reported top-five difference
was index 2741, model input position 2921 (181 + 2741 - 1). All 83
sets of scores through the first ID change at index 2823 differed.
Both modes had zero cache hits and zero preemptions. Neither the
shorter cap nor requesting scores is necessary to see those two
paths. No evidence of a speculative-only failure. Across modes, scores
differed at 51 and 47 of 3072 positions respectively even though IDs
matched. These are observations, not post-filter sampling probabilities
or proof of the first internal difference. R164 remains a distinct
text witness without archived IDs.

The separate raw logprobs=10 control reproduced R165 IDs in both
modes. At 8192 the model ranked " The" (-0.6222) ahead of " AN"
(-0.9972). At 32512 it ranked " SAP" first (-0.1844). The unchanged
plain 8192 gate remains failed. Reordering greedy choices, truncating
or adding a grammar to unconstrained requests would change semantics.
Keep explicit chat and structured controls separate. Each historical
check passed. Exit zero, d08e2271326f restored with HTTP 200, smoke,
stream DONE and lease release verified. Session ie027-queuesample-TcmYPN6K.

### R167–168 native sparse membership on identical scores

[Observer, control and replay](../../benchmarks/results/20261218-ie027/draw/ties-r168).
Target only. R167 ie027-qmembership-rLREfS5h monitored R166's full
application capture and two scored probes. R168 ie027-qties-VRfsApGC
extended this to four probes and repeated native selection offline
inside each worker on the full run's tied row. No changes to live
selection. The three original modules are from the stopped R166
direct container. Name each by replacing / below vllm with _.
Run prepare.py in a fresh copy of R166's setup with an empty trace
directory. Adjust session names for isolation, insert enough.py after
each scored repeat starting with the second to break on a second
membership, and regenerate input hashes before launch. Bind only
the derived modules and private trace directory as in prepare.py.
Use report.py SESSION 3 for R167 or SESSION 5 for the retained R168.
Synthetic malformed indices, stale positions, wrong owner and incorrect
visibility were rejected offline.

On both ranks observe positions 2918–2923 for the single live row.
Across ten QSA layers only layer 15 at 2921 had an exact cutoff tie.
The 730 visible scores in a 32768-column row tied blocks 486 and 586
for the last of 512 places. All eight instrumented generations followed
the first R166 prefix with 486. The alternate live path was not captured.
On the identical visible scores replay the installed top_k_per_row_decode
128 times per rank per tail fill. Membership after sorting:

| Rank | Invisible fill | 486 | 586 |
| --- | ---: | ---: | ---: |
| 0 | -1e6 | 29 | 99 |
| 0 | +1e6 | 31 | 97 |
| 1 | -1e6 | 30 | 98 |
| 1 | +1e6 | 30 | 98 |

Both sets satisfy top-k. Neither dropped a higher score. Sorting the
chosen IDs cannot settle cutoff membership. This establishes a real
source of variation. It does not prove end-to-end causality. Both
sessions restored d08e2271326f with smoke, HTTP 200, stream DONE
and free lease. Probe timings do not establish serving performance.

### R169 opt-in QSA decode tie handling

[Two-mode receipt](../../benchmarks/results/20261218-ie027/draw/ties-r169).
Session ie027-stableties-7fRgVrwx repeated R166 with the new helper
mounted read-only on both arms, RADIANCE_QSA_STABLE_TIES=1 and no
observer in the model. Same image as R166 for this screen. The flag
operates inside the existing QSA ordering path on decode at budget
2048 and compression four. Given valid native top-k output, retain
all scores above its minimum. Fill the remaining slots with tied IDs
from left to right, then use the existing logical traversal order.
The largest already selected tied ID bounds the scan because there
must be at least as many ties at or below it as are needed. No
layer, prompt, position or checkpoint-specific routing. Assumes valid
native top-k on non-NaN scores. This does not correct arbitrary scorer
or native ranking errors. Adds a decode kernel and 2048 bytes per row
of logical temporary storage.

In upstream/vllm-qwen4-engram/ie027/qsa_ties, build with
`docker build --network none --pull=false --build-arg BASE=radiance-local:ie027-mixed-gate-r149 -t radiance-local:ie027-stable-ties-r169 .`
after checking the base ID against compose.ie027-queue.yml.
The pinned installer reproduces the mounted helper byte for byte
(8fa4818e7f4528033b0496a9a0664cf988104765de9bfe2ac6fc2acea7591525)
and rejects reapplication. Append compose.ie027-ties.yml after the
queue overlay to use the experimental image. Remove only the ties
overlay to restore R163. Never apply the HSA override here.

For check_ties.py put the installed radiance_qsa_order.py alongside
the fixture. Run python3 -B check_ties.py with TRITON_INTERPRET=1 on
CPU and unset for guarded GPU execution. R169 ran both, the latter
at direct startup before vLLM. The fixture compares opposite tie
choices against stable CPU ranks at 1, 4 and 8 rows, including graph
replay, visibility changes and restoration. It includes the two IDs
from R168 on constructed scores. The printed cuda device label is the
PyTorch API for ROCm.

Within mode both scored runs now agree on 3072 IDs and all reported
top-five scores. Both full modes agreed on 8192 IDs, diverging from
the R166 full trace at 6250. This changed sampled history is retained.
Neither produced a final answer. Between modes 51/3072 top-five sets
still differ in each pair. Direct 106.97 s, draft 71.42 s on the full
case. No standard TPS inference. December 9 passed both modes.
Raw retrieval IDs matched R166 including failed 8192. No preemptions.
Restored d08e2271326f, smoke, stream, HTTP 200 and lease verified.

### R170–171 packaged standard comparison

Use the R169 package and flag after the queue profile. Repeat the
R162 draft and R151 direct procedures with the same measured model
name and no observer or bootstrap. Compare the three journals listed
in each match receipt with draw/codegen/compare_standard.py.
[R170 DFlash2](../../benchmarks/results/20261218-ie027/draw/standard-r170.json)
and [R171 direct](../../benchmarks/results/20261218-ie027/draw/standard-r171.json)
matched each other and R151 direct in all six fields for all 207
requests. See [cross-check](../../benchmarks/results/20261218-ie027/draw/standard-r171-match.json).
One start per mode. R170 reached 152.45 weighted decode TPS against
77.92 direct (1.96×). Accepted 50677/89604 proposed tokens.
Zero preemptions. Peak sampled R170 VRAM 17.22 GiB per GPU, maximum
junction temperatures 81 and 82 C. R162/163 without tie repair measured
152.94 and 153.10. The small difference is within a single unreplicated
candidate comparison. Do not claim a speed gain from the tie change.

| Submitted | Peak active | Aggregate output TPS | p95 TTFT s |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 140.45 | 0.193 |
| 2 | 2 | 153.95 | 4.144 |
| 4 | 2 | 169.31 | 8.676 |
| 8 | 2 | 173.49 | 18.646 |

In both modes only 40/96 concurrency requests had visible content,
85/96 hit length. Raw plain 8192 still failed, chat and regex passed.
Sessions ie027-tiestandard-pRM2SuA8 and ie027-tietarget-6UiE4Wo6
both restored d08e2271326f with smoke, streaming, HTTP health and free
lease. Release review remains open.

### R172–173 owner quality comparison on the packaged candidate

[Paired report](../../benchmarks/results/20261218-ie027/draw/owner-r173.json).
Repeat R153 and R154 with R169 ties and R163 queue flags, the R170
image and qwen4-dev served name. R172 ie027-tieowner-pzPt4lPy direct
and R173 ie027-tieowner-TP3RH3pS draft. From draw use the R164
private procedure separately for changed application outputs on both
arms. Run compare_owner_replay.py with the absolute Experiments prefix
ie027-r172-FUA2j7rT for both arguments followed by changed-r173.json
then changed-r172.json. Each grade receipt is bound to its own raw file.
This paired report preserves changed EF text when the fresh EF relay
grade is available and still requires its historical pass/fail result.
Historical match and fresh paired match are separate fields.
Swapping grade receipts is rejected. R154 and R164 still reproduce
their original report bytes.

Both modes scored 37/42 with identical failing indices, responses
and finishes across modes. Against R113 each matched 39/42.
EF index 1 and application 3 and 14 changed. All three again hit
8192 and failed fresh grading. No changed response inherited its
previous grade. Each arm generated 50704 tokens. Total request time
668.53 s direct versus 422.71 s DFlash2 (1.582×). This excludes
grading, server startup and restoration. DFlash2 accepted 29773/63402
proposals including smoke. Neither arm preempted. Both restored
d08e2271326f with smoke, HTTP 200, stream DONE and free lease.

### R174 · Sustained load and functional checks on R169

[Session receipts](../../benchmarks/results/20261218-ie027/draw/integrated-r174)
for ie027-tiesoak-tkQ3n27P. Repeat R69 on the R170 profile with an
independent cache salt and prompt nonce for each wave. Run the R152
draft tool, whitespace and device GDN gates in that same process,
then the R163 fresh pairs. Use check.py soak --exit-status exit-status.txt
--require-wave-time against the captured wave and host records.

Eight cycles in 1,265 s completed 192 requests. Each request reserved
32 generated tokens. The 16 submitted at 8K queued behind two active
slots. No preemptions, cgroup swap, memory-limit events or OOM events
observed. Peak cgroup memory 24.39 GiB, minimum sampled host available
46.37 GiB, maximum sampled junction 82 C on each card.

| Prompt tokens | Submitted per wave | Peak active | Median aggregate output TPS including prefill | p95 TTFT s |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 16 | 2 | 18.10 | 28.07 |
| 32,512 | 4 | 2 | 4.44 | 28.67 |
| 65,024 | 2 | 2 | 2.11 | 31.06 |
| 130,048 | 2 | 2 | 0.93 | 68.89 |

All 30 tool-schema attempts, 40 client-tool requests, 40 open-object
requests and four alternating whitespace requests passed. Three GDN
prefix resumes each recovered 4,352 cached tokens and matched cold
output. These results use device KV only.

| Total tokens each | TTFT faster / slower s | Aggregate output TPS including prefill | Median request decode TPS |
| ---: | ---: | ---: | ---: |
| 65,536 | 14.40 / 30.80 | 15.57 | 68.27 |
| 131,072 A | 32.72 / 73.78 | 6.70 | 51.32 |
| 131,072 B | 32.69 / 72.95 | 6.81 | 60.51 |
| 131,072 C | 32.72 / 73.21 | 6.79 | 60.51 |

All four pairs had two active requests and no sampling errors. Each
generated 256 tokens to the length cap. This verifies capacity, without
establishing answer quality or longer output budgets at the same input
length. The original endpoint d08e2271326f returned HTTP 200 after
smoke and streaming. The exclusive lock was independently reacquired
and released. Production remained stopped.

### R175 · Repeat start and structured retrieval

[Standard](../../benchmarks/results/20261218-ie027/draw/standard-r175.json),
[comparison](../../benchmarks/results/20261218-ie027/draw/standard-r175-match.json),
[retrieval and restoration](../../benchmarks/results/20261218-ie027/draw/integrated-r175)
and [plain control](../../benchmarks/results/20261218-ie027/draw/retrieval-r175.jsonl).

Session ie027-tierepeat-8bga2kfS repeated R170 on a clean start.
All 207 checksummed requests matched R170 speculative and R171
direct in all six fields. Weighted decode including reasoning reached
151.86 TPS versus 152.45 on R170 and 77.92 on R171. This establishes
two measured starts in range for R169. It cannot estimate the worst
case or long-term restart reliability. Accepted 50,683/89,589 proposals.
Zero preemptions. Peak sampled VRAM 17.22 GiB per GPU and maximum
junction 82 C on each. Of 96 concurrency requests, 40 had visible
content and 85 hit the length cap as in R170.

| Submitted | Peak active | Aggregate output TPS | p95 TTFT s |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 141.03 | 0.185 |
| 2 | 2 | 154.14 | 3.860 |
| 4 | 2 | 169.82 | 8.819 |
| 8 | 2 | 172.53 | 18.809 |

Repeat the registered raw JSON and regex retrieval commands on
each transport. Body passed 8/8 across all four lengths. Streaming
passed 4/4 at 8192 and 130048, including output IDs identical to the
corresponding body. Plain 8192 still failed the first-line requirement
and reached length. Native chat and explicit regex stopped correctly.

The separate long-tool client exited 1 before inference because
benchmarks/fixtures/tool-schema-multitool.json was missing from the
scratch copy. No pass credited. The original endpoint was restored,
smoke and streaming passed, HTTP 200 and free lease verified.

### R176 · Integrated regression on both modes

[Receipts](../../benchmarks/results/20261218-ie027/draw/integrated-r176).
Session ie027-tiepanel-mYXjIWuL used the R171 direct and R170 draft
profiles sequentially under one lease. Repeat R141 with the R169
package, dynamic queues disabled and four-core override. Use the
same BetterBench nonce sequence. Run the R76 natural order tests in
each lane after its paired panel. For the draft append the registered
long-context tool command with the matching run_client_tool_gate.py
and benchmarks/fixtures/tool-schema-multitool.json. Verify fixture
SHA256 8d2a6837ccfa3858763632a1ef1521928deafc9762fc166dcc960293b27dab94
and enumerate package_auto and package_strict before starting.
This recovers the R175 client-side staging failure.

From the session root run draw/codegen/compare_panel.py. For each
lane create panel-LANE/parameter pointing to the lane and
panel-LANE/gate pointing to the session gate directory. Run
check_order.py panel-direct panel-draft, then export_order.py on
each panel, then benchmarks/bin/verify_outputs.py on the two exports.
Use the check_order and export_order scripts in benchmarks/results/20261218-ie027.

* The 48 requests covering 163, 166, alternate peers, reversed order,
  held-out prompts and queue transitions matched in both modes. All
  24 prior regression requests also matched the historical direct
  control. Repeated inputs matched within mode. The shortest measured
  overlap for a two-request group was 511 ms. Peak two active and two
  queued. DFlash2 accepted 18,488/32,655 proposals. Zero preemptions.
* Of the 72 requests per mode, 27 contained final content and 16 ended
  with stop. This is response agreement at fixed caps. Use the separate
  owner suite for quality.
* All solo and mixed natural-order comparisons passed for both prompts,
  including IDs, text and finish. The seeded export matched 24/24
  requests in 15 cases. All 12 long-tool outputs passed at 64,511–64,516
  and 122,872–122,877 prompt tokens, including three strict streamed
  repeats per length. No client tool was executed.
* Session exit 0. Restored the original d08e2271326f endpoint with
  smoke, streaming DONE, HTTP 200 and lease release verified. The
  production container remained stopped.

### R177 · Current installed-image contracts

[Checks, exits and fingerprints](../../benchmarks/results/20261218-ie027/draw/installed-r177.json).
Repeat R71 on the R169 image, using the R170 model and narrow seccomp
paths, and check_qwen_open_object_schema.py from 4b40923d. This version
also checks wire handling of rounded and exact integer bounds. Mount
the same packing files read-only, use the registered test selection
with pytest cache disabled, and keep all containers offline and without
devices. Set Docker pull policy to never. Preserve the R71 two-CPU,
6 GiB limits and the separate reader limits of 0.5 CPU and 1500 MiB,
with no container swap.

Session ie027-tiecontracts-xsZ81Pmq passed all 14 gate commands,
including ten selected KV tests. Original open-object and grammar
labels here use --native-registry. Use R126 for legacy coverage.
pread and io_uring each selected the requested backend and passed
26 cases. Draft packing passed 19 tests and three subtests. These
are CPU checks against the image, separate from hardware dispatch.
The experimental endpoint remained healthy and the lease was released.

### R178–179 · Native checks and observed GDN scheduling

[Native checks](../../benchmarks/results/20261218-ie027/draw/integrated-r178)
and [schedule recovery](../../benchmarks/results/20261218-ie027/draw/integrated-r179).
R178 ie027-tienative-XAHB0IuN repeated R86 on the pinned R169 image
with the ties and queue flags. Use the same read-only fixtures and
seccomp profile. Append the R72 Quark and noise tests to native.sh,
mounting the scripts under /run-fixture. Expose only PCI 0000:03:00.0
for this isolated portion. All ten commands exited zero.

* FP8 QSA 10 passed, GDN chunk resume two seeds, recurrence ten cases,
  Triton layout three passed. These isolated tests complement the R169
  tie fixture and live workload. They do not establish universal parity.
* Buffered, pread, io_uring and pinned embedding graph checks each passed
  two cases. The live candidate uses io_uring.
* Quark 12/12, worst relative error 0.2923%. Independent noise greedy
  exact, maximum observed native target error 0.001725.

The following TP2 schedule client failed to import run_kv_offload_restore_gate
before sending a request. R178 exited 1 with the endpoint restored.
R179 ie027-tieschedule-r23aag0U staged that dependency in benchmarks/bin
and repeated only the schedule portion, with the R175 service and
--enable-logging-iteration-details. Before acquiring the lease run
both GDN clients with --help from the staged tree. For long tools,
call fixtures() there as well and verify both package cases. Checking
only command-line syntax missed the R175 fixture dependency.

Repeat R87 with the isolated log window. All three 8,715-token cold
prefills split into 4,352 and 4,363. Each 4,353-token primer let the
resume reuse 4,352 tokens and schedule just one 4,363-token suffix.
All resumed IDs, text and finishes matched. The full log and the
timing-free extract produced identical schedules. Recheck with

```bash
d=benchmarks/results/20261218-ie027/draw/integrated-r179/draft
python3 benchmarks/bin/check_gdn_prefix_resume_live_steps.py "$d/gdn.json" "$d/iterations.txt"
```

R179 exited zero. Both sessions restored d08e2271326f with smoke,
streaming DONE, HTTP 200 and independently verified lock release.
The native and TP2 candidate containers were stopped. Production
vllm-radiance remained stopped.

### R180 · Offline staged-client check

Run from the staged benchmark tree **before** requesting a hardware
lease. For a partial staging directory, select the clients in the
planned panel. Run with the same interpreter as the live clients.

```bash
set -e
python3 -B benchmarks/bin/run_long_context_tool_replay.py --preflight
python3 -B benchmarks/bin/check_gdn_prefix_resume_live.py --help >/dev/null
python3 -B benchmarks/bin/check_gdn_prefix_resume_live_steps.py --help >/dev/null
```

The first command loads the actual fixture file, requires one automatic
and one strict package case, checks their tool names and strict flags,
and serializes small tokenization payloads offline. It does not call
the server or produce a qualifying result. Live replay uses the same
case validation so an empty selection cannot pass through all([]).
The GDN commands exercise the staged import chain including
run_kv_offload_restore_gate.py. Keep the R175 and R178 startup failures.

The registered client-tool-gate-cpu suite passed ten tests including
missing-file, empty, incomplete, duplicate and incorrect strict-flag
controls. On ai-deploy the three commands passed in isolated scratch
ie027-preflight-7jWhhqBP. For each R176 request, locate its summary
by request SHA256, count InvoiceMigration record declarations in the
user message and rebuild fixture_payload using the recorded target
and case. With R176's generation settings all twelve JSON request
bodies were byte-identical. No GPU run or raw acceptance change.
