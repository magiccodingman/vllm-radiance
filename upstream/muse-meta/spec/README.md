# Muse Efficient speculative experiments

These interventions are offline research artifacts. Use isolated gfx1201 runs. For TP1 follow the [single-card build](../../../performance/README.md#single-card-efficient).
Do not replace a shared plugin. The baseline is the INT4 Efficient RAD2 plus the grouped
target head described in [the tuning note](../../../docs/diagnostics/MUSE_INT4_TUNING.md).
The associated Builder revision is 0b5fc2e0673a775523843fa21004cc3f091eeea3 (!118).
Use its generated muse.cpp, trellis_partition.h and matching standalone checkout.
The script verifies source hashes. Each mode gets its own fresh directory.

```bash
for mode in fp8 shared rep temp; do
  bash build.sh "$BUILDER" "$STANDALONE" "$mode" "$WORK/$mode"
done
```

Mount just that mode's museglimmer.so over the model architecture plugin,
and the grouped kernel over museqad.so. Keep every other library fixed.
The shared mode wires DFlash2's existing target-head option with a separate FP32
logit buffer for the exact TP2 Muse vocabulary geometry. The rep mode replicates
draft layers and their window, retaining sharded vocabulary. The temp variant
changes only the coupled proposal temperature. None changes the target sampler.
The fp8 adapter accepts DFlash2 block E4M3 with BF16 scales and skips the
unsupported optional gated fold in the draft. Leave the original plugin mounted
for IQ8R. Do not mix arbitrary weights or untested plugins with these patches.

## Prepare candidate copies

Use the BF16-expanded INT4 assistant from source revision
1966a87abdb368b106ae19d1382667ecf6d0b928 prepared by the parent directory's
draft.py. Use a read-only base and a fresh output path. In the isolated CPU
conversion container with the corresponding plugin, run each plan first.

```bash
rad-convert --replace-draft /base.rad /draft -o "/out/$mode.rad" --recipe "/out/$mode.recipe" --plan-only
rad-convert --replace-draft /base.rad /draft -o "/out/$mode.rad" --recipe "/out/$mode.recipe"
python3 audit.py /base.rad /out/iq8.rad /out/fp8.rad
```

Only fp8 and iq8 require conversion. The combined plugin uses the fp8 file and applies both the fp8 and shared patches. The measured FP8-only binary is identified as native3 in the receipts. The projection rules come from
data/recipes/sage-a1.5-fp8-df2.recipe and nanbeige4.3-3b-iq8r-df2.recipe
in the matched standalone source. Exclude draft_head. The audit compares hashes
of 576 retained payloads by name, without comparing file placement or metadata.
These eight-bit tests expand previously compressed projections. Quantization
cannot recover information lost by the original assistant.

## Measure

Use the config, waves and component digests in the [receipts](../../../benchmarks/results/20261222-muse-spec/receipts.json).
Use the existing lease and restoration procedure on an idle research endpoint.
After the traffic.py panel, run python3 spec_workload.py OUT from the parent
directory. Create an empty OUT/sampled first for the temperature 0.7 panel.
Run only one client against the isolated endpoint on loopback port 18746.
These synthetic prompts force 192 tokens, including any post-EOS tail. Do not
interpret throughput or sequence agreement as an assessment of response quality.

Run the payload fixture with python3 test_audit.py and summarize a receipt
file with python3 summary.py PATH_TO_RECEIPTS. Check the plan for profile-ops,
which adds synchronization. Compare run-local controls and keep sampled and
greedy data separate. The metric denominator includes rejected proposals.
A smaller draft denominator can improve acceptance and slow the workload.

## Flagship follow-up

Use [the December 22 evidence](../../../benchmarks/results/20261222-muse-peak/).
The build modes `short2` and `short8` keep the shared vocabulary and change
only the short DFlash2 block to 2 or 8 rows including the anchor. `chained`
keeps the original block size and requests the existing AQL dependency path
only for a speculative model. Check actual activation in runtime logs. Do not
set these flags for unrelated architectures.

For a receipt, put its `wave_inputs` array into a private copy of waves.json
beside traffic.py, sanity.json and prefix.json. Each row gives concurrent
requests, input length, output cap and an optional integer at position 10.
Reusing that integer is intentional for the second 128K pass. Put the config
in OUT/config.yaml and write chat to OUT/tasks. On a freshly admitted server
with the exact file and plugins, run the following from the private directory.
Use the last two commands only for lanes carrying natural and mix records.

```bash
python3 traffic.py OUT >OUT/rows
python3 natural.py OUT
python3 spec_workload.py OUT
```

The natural panel checks simple content and structure without running generated
code. Each task can stop at EOS. Compare durations as well as total generated
tokens, including reasoning. For the short drift panels start telemetry.py RUN
after the previous endpoint stops. The lease wrapper writes session-timing.tsv
with monotonic seconds and lane events, including restore_begin. Run
`python3 spec/clocks.py RUN` for per-wave summaries. Older back-to-back drift
waves have estimated boundaries counted backwards from lane end. Never use
this estimator across intervening tasks. Sampling at 250 ms gives context for
multi-second shifts, not kernel-level timings. The kernel's link attributes
and the GPU power-state table can report different widths.

For the follow-up queue panel use `python3 natural.py OUT --queue` after
the two short warmups. Each of two synchronized submissions requests the
four tasks eight times with distinct session tags, 32 requests total per
wave. These are short synthetic tasks. Report wall time, matching responses,
finish reasons and token totals together. A longer answer can raise tokens
per second and delay the last task. Use
`python3 spec/flagship.py PATH_TO_RECEIPTS` to verify the streaming
denominators and print per-wave results, optionally passing
`--run muse-peak-0ctsng3w`. Measured durations include request overhead.

The default verifier rejects a nonzero session exit. To inspect all completed
lanes, including the ones before the documented six-row refusal, add
`--include-partial`. The output retains session_exit. The launch resolver
always requires a clean session.
