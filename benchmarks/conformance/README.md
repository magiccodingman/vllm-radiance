# Numerical and state conformance support

Start with the [Radiance diagnostics index](../../docs/diagnostics/README.md) to select an existing tool or add a witness.

This is the portable support used in the
[M1/M8 and eager/compiled investigation](https://github.com/Terrydaktal/d7-rdna4-report/blob/main/reports/d7-rdna4-2026-09-17/REPORT.md).
It compares implementations against a declared reference; passing finite samples
does not prove arbitrary-input equivalence or model task accuracy.

```text
conformance/
├── src/qwen_r9700_lab/   # preserved module names and source identities
├── tests/               # synthetic CPU regressions and negative controls
├── configs/profiles/    # explicit serial GDN arithmetic contract
├── SOURCE_PROVENANCE.json
├── pyproject.toml
└── uv.lock
```

Install and run the CPU suite without loading a model:

```sh
uv sync --project benchmarks/conformance --group dev
uv run --project benchmarks/conformance pytest benchmarks/conformance/tests -q
```

The top-k comparator consumes aligned full-logit summaries and reports top-1,
top-10 and top-20 set agreement, order agreement, overlap, retained-score equality,
boundary ties and full-row digests separately. Empty domains, mismatched positions,
changed manifests and incomplete evidence are errors. It does not decode tokens.

The other modules provide logical-state comparisons, transition invariants,
tentative-output checking, fault injection, source/binary binding, exclusive GPU
leases and checkpointed worker supervision. Abstract proofs and CPU simulations
remain distinct from native GPU qualification. Private raw rows and public
aggregate receipts have different storage rules.

For native replay, the companion `benchmarks/d7-repair` submission supplies the
actual source-bound workers and numerical repair adapters. Build and qualification
receipts must match before those adapters can be installed. Production defaults
and container builds are unaffected by this support package.

The Python namespace is retained to preserve compatibility with existing sealed
workers. Renaming and narrowing this dependency closure can be reviewed separately
from the initial import. The standalone CPU suite is the publication-time check;
the report describes the separate completed pinned-stack GPU campaign.

The companion D7 repair bundle also supplies the source-preserving native call
tape and four-column isolated-stage study. Its evidence auditor rejects missing
layers, changed fixtures, unchecked reference output and failed state recovery.
The combined support/repair CPU suite passes **412 tests**, with one retained
compiler-artifact check skipped. Native qualification is reported separately in
the [public report](https://github.com/Terrydaktal/d7-rdna4-report/blob/main/reports/d7-rdna4-2026-09-17/REPORT.md).

## Radiance test registry and package boundary

`python tools/radiance.py test conformance` selects the CPU support suite.
The dedicated uv environment is separate from the pinned serving image; it
does not upgrade production PyTorch or other runtime dependencies.

This import preserves the original source closure and its hashes. The legacy
`config.py` / `manifests.py` configuration-authoring helpers require the origin
project's schemas and full configuration tree, which are not included here.
Those helpers are not standalone Radiance entry points. The supported boundary
is the documented conformance comparison/replay tooling and synthetic tests;
provide explicit source-bound inputs for native work. No origin-project
configuration discovery or serving-default integration is claimed.

AI deploy integration validation (2026-10-08): the support suite passes 198
CPU tests on the published vLLM 0.30 image. The declared locked uv CPU
environment passes the combined support/repair suite: 428 passed, one
retained-compiler-artifact skip. No native current-stack qualification is
claimed for the source-bound vLLM 0.28 replay adapters.

### Natural failure capture fidelity

Use the strict Qwen4 repeatability runner to emit the private failure witness,
then use `natural_telemetry` and `natural_replay_plan` to bind a selected
disagreement to its two peers and the native verifier step. Replay both peers
with their recorded prompts and primer under the original sampling settings.
Capture an uninstrumented wave and an instrumented wave for each arm, retaining
the native scheduler and verifier logs for both waves.

Run `python -m qwen_r9700_lab.natural_capture_fidelity PLAN OFF ON SERVER_LOG
OUTPUT --side left` for the target. Use `--side right` for the verifier.
The gate checks both peer token histories against the natural witness, the
arrival order and native decision against the original trace, and the
probe-off/probe-on wire and scheduler geometry against each other. Raw
inputs, outputs, logs and state frames belong in private run storage.
Passing this gate establishes capture fidelity at the observed boundary.
State injection additionally requires proof that the source and destination
represent the same logical input history and boundary.

Use `python -m qwen_r9700_lab.qwen4_qsa_projection_replay TARGET_FRAME
VERIFIER_FRAME` to qualify a pair of sealed QSA row-parallel projection
captures on CPU. The command checks logical input, rank, weight shard, and
operand identity before comparing native results with FP64 accumulation and
one BF16 rounding. Run once per rank. Keep captured checkpoint shards in
private storage.

For the retained TP2 layer-eight state fixture, run
`python -m qwen_r9700_lab.native_state_replay_receipt CAPTURE_ROOT PLAN OUTPUT`
after recording probe-off/on fidelity for both arms. The fixture contains
real native scratch-slot re-executions. Qualification requires the
uninjected replay to match the live operator bit for bit, both wrong-state
controls to change the selected request, and every substitution to leave
peer rows exact. This checks the named native consumers before projection.

For the retained layer-seven QSA prefill witness, the
`qwen4-layer7-frozen-prefill-projections` command compares actual M1418
and M2834 peer matrices on the pinned ROCm image. Run it once per rank.
Authenticate request identity and the original operating shape at capture.
Keep the full matrix and output packets private. The runner reports
profiled kernel identities, replays each original batch, and separately
replays the two shapes with the target owner row held fixed. Compare the
local products and TP reduction against the original deferred hashes
before attributing a serving difference to a policy.

The opt-in `qwen4-layer7-explicit-prefill-pin` diagnostic selects an
explicit hipBLASLt algorithm only for the retained BF16 prefill descriptor.
Build the probe from `native/hipblaslt_pin_probe.cpp` against the exact
pinned SDK and run on each private rank capture. A kernel name alone can
map to multiple runtime-local IDs. Compare both original stock hashes,
support status, exact owner rows under peer permutation, and the
wrong-algorithm negative before considering a serving experiment.
