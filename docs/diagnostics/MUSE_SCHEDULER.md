# Live Muse DFlash2 scheduling on two R9700s

Keep the [shared-head profile](MUSE_FLAGSHIP.md) as the general default.
For mixed-bit INT4 Efficient only, try `--route auto` to vary proposal length
without restarting. This is a standalone experiment in !117 on AI Deploy.
It leaves the vLLM paths, production, weights and the FP8 profile alone.

## What changes

The patched engine reads the last scheduled step under the scheduler lock.
It counts token-producing, speculation-eligible sequences still owning their
slots and uses their maximum context including the scheduled input. The next
pass uses one geometry across that group. It can lag a sudden arrival or exit.
Queue length and configured capacity do not set the depth.

| Active decodes | Proposed tokens | Rows including anchor |
|---|---:|---:|
| 1–2 below 49,152 tokens | 15 | 16 |
| 1–2 at or above 49,152, or 3–5 | 7 | 8 |
| 6–23 | 3 | 4 |
| 24+ | 1 | 2 |

On descent the two-row choice holds through 21 and four rows hold through
five. These are engineering thresholds inferred from sparse measurements.
The precise cutovers have not been optimized. The plugin declares matching
convolutions, selections and coupling operations for each short shape.
Only the muse-auto-v1 chain with 16 full rows, 15 proposals, four nominal
short rows and threshold three enters this policy. No new acceptance rule
or branch verification is involved.

## Matched session

[Receipts](../../benchmarks/results/20261222-muse-auto/receipts.json),
MCAo5hC1. Same rebuilt core, grouped vocabulary, mix-efficient-df.rad, TP2
exact transport, i8 KV, 4096 batched tokens, text only. Separate cold
servers in order, each with startup checks and a 32-output warmup. The shared
plugin a0 uses 15 proposals then three from three active. The adaptive plugin
a1 varies depth. Each short wave below has 171 input and 256 forced output
tokens per request. Sampled peak active reached the submitted count.
These are single waves including TTFT, distinct from the earlier BetterBench run.

| Active | Shared aggregate TPS | Adaptive aggregate TPS | Shared / adaptive p95 TTFT (ms) |
|---|---:|---:|---:|
| 1 | 241.8 | 175.2 | 92 / 101 |
| 4 | 480.5 | 542.8 | 262 / 257 |
| 8 | 752.7 | 742.8 | 401 / 420 |
| 16 | 947.1 | 927.1 | 697 / 717 |
| 32 | 903.8 | 982.7 | 1,953 / 1,992 |

At 65,024 input tokens with 256 forced outputs, estimated solo decode
rose from 48.3 to 86.8 TPS fresh and 48.3 to 87.0 on repeat.
Both cached 63,488 tokens on repeat. TTFT was 18.93 / 19.09 seconds fresh
and 0.534 / 0.539 seconds repeated. Overall TPS was 10.6 / 11.6 fresh
and 44.1 / 73.7 repeated. The smaller draft primarily helped decode.
Both profiles use 15 proposals at short C1. After the long waves their
short solo rates converged to 171.1 / 170.4 TPS. The earlier spread is
consistent with the known solo variation. The experiment cannot establish
a causal solo penalty or a stable speedup across restarts.

## Controls and rejected policies

In preliminary B6kIrKQY, a0 was the first adaptive prototype, a1 the rebuilt
unmodified control and a2 the same prototype as a0 with draft-max-lanes 1.
Logs confirm plain target steps above one decoding sequence. There were still
short solo tails with draft work. C4, C8 and C32 went from 524.5, 674.4 and
864.7 TPS to 180.2, 347.4 and 833.7. Keep drafting under load. C16 was
absent from that screen. The final implementation holds the hysteresis band
during sustained drain and skips empty feedback samples. A preliminary
startup (ZXl04AKK) failed to find the plugin directory and supplied no
measurements. The explicit RADIANCE_HOME setting fixes discovery.

MCAo5hC1/a2 explored a separate cost controller without the long waves.
Any presence of MUSE_TRIAL_FEEDBACK activates it, even a string zero.
For an unchanged solo decode it compares two windows of 12 observations,
skipping two pipeline steps after a change. A yield below 3.5 tokens per
step and over 6 ms per emitted token triggers a seven-proposal trial. It
keeps seven only for a cost reduction above 5%. The proxy is wall time
between scheduling decisions divided by accepted output counts over the
window, including scheduling effects. This is a one-trial heuristic per
stable interval. A change of sequence signature, a non-decode step or a
gap of at least 500 ms resets the comparison. The feedback lane reached
206 and 207 TPS on short solo waves and 986 at C32. Its serial fixed panel
reached 193 TPS but greedy case 1 changed. Startup variation and different
prior context prevent attributing the speed change to feedback. Leave it
out of the profile.

## Requests joining and leaving

All three lanes passed 8/8 small chat and tool checks. The five fixed
192-token cases ran individually and in one group. Shared and adaptive
produced 10/10 identical hashes across lanes. Aggregate serial / grouped
rates were 136 / 384 and 142 / 396 TPS respectively.

The staggered probe kept a 768-token greedy stream running, adding peers
after 400 ms. The controller shortened to one proposal in the largest
wave and returned to 15 as peers finished. Focal completion times in seconds
and the start of the first different 32-token chunk relative to shared
solo are below. A chunk identifies a range, not an exact divergent token.

| Peers | Shared | Adaptive | Shared chunk | Adaptive chunk |
|---|---:|---:|---:|---:|
| 0 | 6.99 | 5.01 | equal | equal |
| 7 | 7.89 | 5.62 | 192 | 576 |
| 31 | 10.78 | 8.02 | 256 | 192 |
| 0 again | 7.00 | 5.01 | equal | equal |

Adaptive matched 40/42 streams with shared. Only the two interrupted focal
histories differed. Both profiles exhibited peer sensitivity. Equal arrival
delays do not imply equal token positions at arrival. These results cannot
separate scheduling, arithmetic and draft effects. The speed difference was
also present without peers, so do not attribute the full gap to scheduling.
The feedback experiment entered 13 trials, matched 9/10 fixed histories
and 38/42 staggered streams, changing even the solo focal result.
Keep it research-only. Before promotion, replay the mismatches with
token-aligned arrivals and alternate startup order across repeats.

Sampled peak usage was 23.368 / 23.354 GiB on the two cards in all three
lanes. The previous experimental service was restored with streaming smoke
and the lease released. A clean build reproduced both registered digests.
The verified bundle rendered the measured YAML settings. No production change.

## Reproduction

Use the matching standalone Radiance 2.11.0 source, Builder !118 plugin
inputs and the retained extracted CMake package on AI Deploy. The build
checks patch input hashes, copies the source into a new directory and uses
the pinned local ROCm image without GPU access. The host needs g++, patch
and ninja. Keep the new directory outside the source tree.

```bash
Q=upstream/muse-meta
A=$Q/spec/auto
R=benchmarks/results/20261222-muse-auto/receipts.json
g++ -std=c++20 -Wall -Wextra "$A/test_policy.cpp" -o "$TMPDIR/test_policy"
"$TMPDIR/test_policy"
"$A/build.sh" "$SOURCE" "$BUILDER" "$NEW" "$CMAKE_PACKAGE"
python3 "$Q/spec/flagship.py" "$R"
python3 "$A/compare.py" "$R"
python tools/radiance.py profile --model "$RAD" --assets "$ASSETS" --route auto --experimental --format bundle
```

Use a private TMPDIR. Add auto.so and muse-auto-core to the
[verified assets](../../performance/README.md#explicit-muse-efficient-specializations).
Use the bundle's read-only mounts and environment with an isolated server.
Do not replace any installed executable. To reproduce a0 use the same
core and environment with the shared plugin in a separate experimental
launch. For a2 add MUSE_TRIAL_FEEDBACK=1 and omit the last three waves.
Follow the [panel setup](../../upstream/muse-meta/spec/README.md) on a
fresh server per lane using its wave_inputs and the exact config. Run
traffic.py, spec_workload.py, natural.py and transitions.py in that order,
each with the lane output directory as its argument. The final script
uses the same local port 18746 and records only token chunk hashes and
timing. Return to the unmodified executable and shared plugin on rollback.
