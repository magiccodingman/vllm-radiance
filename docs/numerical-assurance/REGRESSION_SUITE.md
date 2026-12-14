# Regression suite

| Tier | What to run | Evidence |
| --- | --- | --- |
| Pull request | `python tools/radiance.py test pr` | Bundle authentication, owner and geometry admission, installer source drift, historical parser and KV contracts. |
| Diagnostic development | `uv run --project benchmarks/conformance --locked --group dev pytest benchmarks/conformance/tests` | Shared evidence classification, causal attribution, ownership, state layouts and negative controls. |
| Native investigation | `python tools/radiance.py test qwen4-numerical-diagnostics --dry-run` | Lists custody-bound GPU checks and prerequisites. Use the pinned image, authenticated frames, expected stock result and exact runtime ABI for each gate. |
| Upgrade or release planning | `python tools/radiance.py qualify upgrade` and `python tools/radiance.py qualify release` | Review all applicable CPU, package and hardware gates against the changed stack. Run the hardware gates under the approved qualification window. |

When upgrading ROCm, compiler, kernels or model architecture, resolve the
applicable rows in the [model qualification matrix](MODEL_QUALIFICATION.md).
Choose reference and experimental arms before collecting evidence. Re-run
both the historical negative witness and a known-good control when the
runtime path still applies. State when archived fixtures cannot be loaded
by the new ABI. Record the exact commit, installed image, checkpoint and
worker hashes, GPU PCI IDs, command and observed dispatch in each
qualification receipt.

The QSA bundle and installer tests run on ordinary PR checks.
A green installer test establishes source and wiring integrity. It does
not cover runtime GPU startup or observer fidelity. GPU gates should
retain the original failing requests, matched controls, and a held-out
case. Keep raw private fixtures out of Git. Publish only digests and
sanitized aggregate evidence.

## Live hybrid prefix resume

Run `gdn-prefix-resume-live` against an isolated server with chunked
prefill, hybrid prefix caching, and request-level cached-token reporting.
On vLLM 0.28, set `--enable-prompt-tokens-details` at server startup.
Verify the actual cache-block width before selecting the prompt geometry.
A server-wide cache-hit percentage cannot authenticate the three
per-request counts. The gate requires zero cached tokens for the cold
request and primer, and exactly two cached blocks for the resumed request.

By default the gate needs iteration histogram buckets at
`2 * cache_block_tokens - 1` and the prefill budget. Older images with
a fixed histogram can use an installed bucket up to
`2 * cache_block_tokens + 10` through `--iteration-cutoff`. This makes
the minimum observed multi-block prefill step stricter. It does not
change the generated-token comparison or the required prefix size.

For the archived Qwen3.8 FP8 TP2 v0.28 image, the guarded profile used
eager execution, max model length 9216, cache block width 2048, aligned
Mamba cache, and a prefill budget of 8192:

```sh
python benchmarks/bin/check_gdn_prefix_resume_live.py \
  --base-url http://127.0.0.1:18746 --model qwen38-ie026 \
  --cache-block-tokens 2048 --prefill-budget 8192 --iteration-cutoff 4096 \
  --output "$RUN_ROOT/gdn-prefix-resume.json"
```

Use a fresh output directory for each run. Inspect the per-request
telemetry marker, cache counts, histogram deltas, and output agreement
before recording a pass or classifying a failure.


## Native MTP first-divergence analysis

Use matched target-only and MTP runs on the same checkpoint and image.
Pin cache geometry and disable legacy dynamic draft before comparing
native MTP. Preserve two runs per case in each mode. The analyzer reads
`control.private.json` and `mtp.private.json` in the guarded capture
directory and emits fixture hashes, repeatability, divergence indices,
and score statistics without publishing tokens or response text.

```sh
python benchmarks/conformance/native/stock_order/assess_mtp_token_wire.py "$RUN_ROOT"
```

The [matched Qwen3.8 receipt](../../benchmarks/results/20261208-ie-026/qwen38-mtp-first-divergence.json)
shows why the repeatability and cross-mode checks are distinct. The
registered `mtp-token-wire-cpu` test exercises the report contract on
synthetic data. A live mismatch still requires internal verifier
localization before proposing a repair.

For the layer-zero GDN study, preserve the original verifier and layer
receipts alongside the new capture. Apply the trace overlays from
`benchmarks/results/20261208-ie-026` only to the pinned diagnostic
image. The added convolution hook splits the original packed serial
output into Q, K and V views without modifying the operands. In the
MTP arm, the observer records the three outputs already produced by
R4D. Both arms must match their own frozen token and log-probability
wire before comparing layer or operation fingerprints.

```sh
python benchmarks/results/20261208-ie-026/assess_qwen38_gdn0.py \
  "$ORIGINAL_TRACE_ROOT" "$CONVOLUTION_TRACE_ROOT" --require-convolution-split
```

The analyzer checks the original layer witness and requires all three
convolution outputs at both matched verifier positions on both ranks.
If a Q/K/V digest differs, compare the logical convolution history
before the differing row. If all three match and the core still
differs, compare the recurrence's selected predecessor state and
arithmetic. Packed serial and verifier state allocations have different
shapes. A comparison of whole physical slots cannot establish that
their logical histories are equal.

## Unsigned certificate width

Run `mhm-certified-unsigned-l1-native` in the guarded gfx1201
diagnostic image with one independently verified physical R9700.
Set `RADIANCE_MHM_NATIVE` and `RADIANCE_MHM_SRC` to the read-only
`benchmarks/conformance/native` and `benchmarks/conformance/src`
directories of the exact MHM-005 measured revision documented in
[MHM005_TRANSFER.md](MHM005_TRANSFER.md). The certificate must defer
all 64 ambiguous cells in each orientation and match the independent
BF16 oracle. Preserve the original signed-radius false-admission word
as the negative control. This gate is separate from live rank and
whole-model parity.

### Isolated serial and verifier recurrence

Use `stage_qwen38_recurrent_capture.py` only with the recorded
single-row convolution overlay, and replay the private position-14
capture with `replay_qwen38_recurrent.py` from the same evidence
directory. Its default control must reproduce both the live serial
output and next state exactly before comparing widths. Authenticate the
selected entry state and prove output identity to the frozen verifier
before using independent rounded and unrounded beta references to
explain the result. The `--unrounded` mode is only for the pinned
single-expression diagnostic and retains all residual discrepancies in
the returned evidence. See [the known issue](../known-issues/GDN-RECURRENCE-BETA-001.md).


The `qwen4-natural-graph-gate-cpu` PR check reuses the retained TP1
eager and FULL receipts. It checks image and rank custody, exact
native prefill geometry, unpadded decode steps, and visibility of
returned-logprob differences even when the token IDs match. To
exercise actual graph dispatch, run the matched hardware panel in
[model qualification](MODEL_QUALIFICATION.md).

### Cross-layer GDN convolution replay

Use the [later-layer capture stage](../../benchmarks/results/20261208-ie-026/stage_qwen38_next_conv.py)
when an authenticated decoder trace shows the same GDN failure signature
at a later site. This experimental stage reuses the private convolution
collector. It preserves the earlier interventions and adds observations
at layers 4 and 5. Keep the previously passing controls and the marked
position attached to the same worker configuration and image.

1. Admit the target with `assess_qwen38_later_conv.py CONTRACT TARGET`
   before launching the verifier. If any frozen wire changes, retain
   the failure and stop the capture sequence.
2. Admit the pair with
   `assess_qwen38_later_conv.py CONTRACT TARGET VERIFIER`. The primary
   layer must retain identical raw operands and the historical distinct
   outputs. The additional layer may already have divergent inputs.
3. Run `replay_qwen38_family_conv.py TARGET VERIFIER RANK --layer4-contract CONTRACT`
   for each rank inside the matching installed image. Mount the sealed
   archives read-only at the paths recorded in their manifests. Require
   exact reproduction of both native routes before interpreting the
   single-row R4D comparison.

Use the guarded GPU fence for the capture and replay. Publish the
fingerprints, dimensions and comparison outcomes. Retain tensors in
private scratch. Interpret a replay on one role's operands as a
controlled arithmetic comparison, even if the roles had different
inputs in the live request.

### Ordered GDN cohorts

For a repeated GDN signature on the pinned TP2 position-15 fixture,
capture several compatible sites in one verifier worker. The
[packet grader](../../benchmarks/results/20261208-ie-026/assess_qwen38_gdn_segment_packet.py)
authenticates the new packets against the frozen wire, exact historical
traces, and each request's owned physical slots. Use `--next-cohort` for
layers 8–10 and 12–14 or `--middle-cohort` for layers 16–18, 20–22,
24–26 and 28–30. Each option selects a sealed capture and a pinned
architecture list.

Run `replay_segment` and `replay_segment_convolution` in the matching
installed image against the admitted cohort. Retain the convolution
and recurrence receipts separately. Confirm the native verifier,
compact output, logical shift and recurrent next state at each site
before assembling a live candidate. Use the same cohort option with
`assess_qwen38_segment_joint.py` to grade the live target against its
predecessor. Require both ranks to match the independently replayed
operands before either writes the live cache. At the first rejection,
retain the differing fields and preserve stock execution for later
sites in that packet. Report both the per-site admissions and the
first unequal decoder layer.

### Speculative packet rollover

The [packet rollover observer](../../benchmarks/results/20261208-ie-026/qwen38_packet_rollover.py)
records a bounded interval of verifier rows and the first successor
packet. Use the [rollover grader](../../benchmarks/results/20261208-ie-026/assess_qwen38_packet_rollover.py)
with the matching target and verifier run directories after their
original wires and endpoint restoration pass.

A position can appear in two packets. Preserve both occurrences,
identify whether each was committed from the following scheduler
boundary, and compare positions only over shared token history. For
the position-17 witness, offset 3 of the packet beginning at 14 is
provisional. Offset 0 of the packet beginning at 17 is the candidate
committed occurrence. Require the recorded accepted count and native
slot map to select the predecessor state before comparing its digest.
A physical slot number alone cannot prove logical state continuity.

### Held-out normalization at BF16 rounding boundaries

Replay the authenticated fixture without starting a model server. Use
the installed image that captured the original words, and mount the
private capture read-only. The serial and verifier arms must agree
on hidden input, residual, weight and epsilon before attributing a
difference to normalization.

```sh
python benchmarks/results/20261208-ie-026/replay_qwen38_norm17.py \
  "$CAPTURE_ROOT" --position 12 --layer 5 --combined-capture --resolve-rounding
```

The driver verifies both original stock outputs before running the
candidate. It checks M1, M4, a relocated focal row, and an eight-row
panel with duplicated rows. The optional rounding pass compares the
actual BF16 words directly to a Decimal calculation when GPU and
CPU casts disagree. Preserve stock words and report ties. Require
full-row agreement with the intended live oracle before a scoped
substitution. The [position-12 layer-5 receipt](../../benchmarks/results/20261208-ie-026/qwen38-holdout-layer5-norm-rounding.json)
records a verified near-midpoint discrepancy on both physical ranks.
The [normalization issue entry](../known-issues/RMSNORM-BATCH-SHAPE-001.md)
records applicability limits. This is a hardware research diagnostic.

For a live Qwen3.8 candidate on the guarded experimental endpoint, use
`check_qwen38_holdout_prefix.py mtp CANDIDATE.json ARCHIVE --position-scores
--candidate-reference qwen38-holdout-score-rows.json` from the IE-026 evidence
directory. Use the frozen private archive and scored receipt from the same
fixture. The collector compares natural output and all three forced-prefix
windows to the serial reference, retains repeatability and speculation
counters, and writes failed numerical comparisons to the receipt. The
forced-panel verdict covers token IDs and reported top-five scores. Pair this
receipt with route and geometry evidence to prove the candidate was active.

For the existing position-12 diagnostic only, add `--marked-window 1/4`.
The runner issues one marked request and checks exact unmarked output and
scheduler counters before and after it. The marked result is reported
separately from the ordinary panel. The other two windows do not exercise
the position-12 intervention.
