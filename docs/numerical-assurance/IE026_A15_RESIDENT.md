# IE-026-A15 · Interactive resident research sessions

[Assignment](https://docs.google.com/document/d/15_WxwwVEIZWTrMtVkxd3ScSOruM1NH-DhO1upmyf1Tw/edit)
· [A14 baseline and guarded wrapper](IE026_A14_LIFECYCLE.md)

A15 keeps the eager TP2 endpoint under the existing exclusive lease.
A process accepts synchronous JSON lines over its owning SSH input.
It has no service listener or pending-work store. The process exits
on EOF or explicit close, and the outer wrapper owns restoration.
The existing wall-time watchdog remains active while the process waits
for a submission and while a bracket runs.

Stage the same pinned Qwen4 image, artifact identity, launch arguments,
and archives in an isolated ai-deploy scratch directory. Copy the A14
runner and A15 submission process together into the staged gate. Prepare
the versioned registry with
[the profile sealer](../../benchmarks/results/20261214-ie026-a15/seal_resident_profiles.py).
It copies only controls listed in the archived input seal. Review the
registry and freeze its SHA-256 in the admitted wrapper inputs. Set
`RADIANCE_GROUPED_OBSERVER_PANEL_LIMIT` to the admitted limit of 8
or 16 at launch. The observer defaults to four when the explicit limit
is absent. Keep the existing independent packet assessor and comparator
as the final evidence grade.

Run `interactive_resident.py RUN_ROOT REGISTRY REGISTRY_SHA256` inside
the sealed eager wrapper after health and smoke. Wait for `ready`, then
submit `{"op":"panel","version":1,"profile":"passive"}` on a single
line. Wait for `drained` and read the structured record and panel evidence
before deciding what to send next. `{"op":"close","version":1}` ends the
session. In the current implementation, the staged compatibility
registry is immutable for that engine. Actual panel preparation and
rank activation occur after each submission. Hot code loading and
graph/model/TP/allocation changes require a fresh launch and independent
admission. An invalid profile or changed source fails closed and exits
into the wrapper's restoration logic.

## Fixed-panel staging checks

For a fixed A14 bracket sequence, run the maintained
`run_resident_panels.py` with the staged run root and predecessors
plus `--preflight-only` before stopping the control endpoint. This
checks all prepared panels without sending an inference request.
Copy only files named in the input seal. Use a fixture suffix such as
`.fixture` for JSON-encoded inputs in an observer panel directory.
The worker reserves `.json` there for receipts and rejects those files
if they exist before activation.

## Interactive pilot and physical stop

The first ai-deploy trial admitted the passive panel after the process
reported readiness. The replay submission was made after the passive
receipt. Three full synchronous brackets drained and matched their
frozen wires. An independent CPU assessment after the failure matched all three
panels against their archived numerical receipts. The pilot used a private A14 compiler
artifact copy despite a changed observer build identity. It is evidence
of interactive submission and wire gating. It cannot establish A15
same-identity reuse or qualified throughput.

Panel four stopped during its probe-off tail. The kernel logged MES queue
failures and a reset start for PCI 0000:03:00.0. The container logged
GPU Hang, a segfault, and worker death. The existing restoration wrapper
failed while stopping the research container and returned 1. A second
bounded exact-target cancellation received no Docker exit event. At the
last authoritative inspection, the research container remained running,
the original experimental container was stopped, and the endpoint was
unreachable. The wrapper's lock had been released. An available lock is
not enough to admit any job in this state.

The fresh A15 eight-panel candidate has been staged separately. Hold
physical testing until the driver, original experimental endpoint and
exclusive ownership have all been verified healthy. No host reboot,
device reset or Docker daemon restart was issued. The continued
authorization does not include a numerical investigation of the fault.
Use the [pilot receipt](../../benchmarks/results/20261214-ie026-a15/interactive-pilot-hardware-stop.json)
for the precise boundary.

Future retained sessions use
[the A15 cache admission helper](../../benchmarks/results/20261214-ie026-a15/admit_resident_artifacts.sh)
to verify an identical launch identity and exact sealed inventory from
a completed A15 run before copying. The stopped pilot's artifact tree
is not a candidate seed.

## Resource sampling for the next admitted trial

The [bounded sampler](../../benchmarks/results/20261214-ie026-a15/sample_resident_resources.py)
starts before research launch and takes timestamped PCI-specific VRAM and
GTT byte readings plus host CPU, available RAM, swap, pressure and NVMe
counters. It reads sysfs and procfs and launches no GPU management process
per sample. Align its timestamps with the existing monotonic startup,
bracket, idle, teardown and restore marks. End at the exit receipt or the
fixed sampling duration. Treat per-phase maxima as sampled lower bounds on
peaks, and attribute allocations using the model loader and runtime pool
reports rather than inferring ownership from a device-wide counter.

## Post-reboot recovery

After the operator reboot, both expected R9700 device nodes were
present and the prior research container had exited. The original
experimental image was started under the existing exclusive lease and
passed the full health, chat, reasoning, tool and streaming checks.
The independent stream receipt has two content chunks, one finish event
and a terminal marker. The fresh eight-panel candidate regenerated its
boot-scoped artifact identity and verified the artifact directory was
empty before its first guarded launch. It uses sysfs sampling instead of
repeated management-tool GPU queries. No causal link between the prior
sampler and the GPU fault was established.

## Minimum-profile admission evidence

The four A14 archived controls each exercised 18 eager packets per
rank, up to two simultaneous owners, eight rows, three drafts per
owner, and maximum zero-based position 68 in captured decode.
Both ranks agree in the
[archived geometry receipt](../../benchmarks/results/20261214-ie026-a15/frozen-a14-geometry.json).
This bounds the captured experiment only. Readiness traffic and held-out
requests remain separate admission constraints. The unchanged research
profile uses 131,072 configured tokens, 2.5 GiB of device KV, a
2,176-token block, two active sequence slots, 4,352 batched tokens,
and DFlash2 width three. Two slots, the existing scheduler and draft
width are required by these witnesses.

The compact candidate will reduce configured context and KV allocation
only. Keep the two sequence slots, batched token and block geometry,
draft width, output lengths and all frozen controls. Use a separate
fresh artifact identity and compare measured device allocations and
exact packets before considering any additional resident worker.

## Eight-panel physical qualification

The first clean A15 scale session ran eight separately submitted
passive/replay brackets after fresh compiler initialization. Every panel
passed the independent archived wire, packet, decoder, verifier and
projection comparison. It exited 0, stopped the research container,
restored the original image and streaming, and released the lease.

The session took 437.57 seconds, or 54.70 seconds per valid bracket and
65.82 validated brackets/hour. This includes 78.74 seconds of verified
restoration and 6.37 seconds of measured submission idle across the run.
Lifecycle excluding requests and drain averaged 28.84 seconds per
bracket. The end-to-end 30–36 second directional band remains a separate
target. The eight-panel result is one physical run and a 3.31x
throughput comparison against the 181-second representative separate
lifecycle, not an inference TPS claim.

Fresh target HTTP initialization took 109.86 seconds from Docker
startup. Target weights took 12.56 seconds, drafter loading 0.40
seconds, and the bundled engine profile, KV allocation and warmup
51.05 seconds. Rank model-load logs reported 12.12 GiB per rank.
Device sample maxima were about 16.76 GiB at startup and 16.78 GiB
during brackets on both cards. Restoring the original profile reached
about 24.46 GiB per GPU. The minimum host availability over the
sampled restoration was about 42.73 GiB, and sampled swap free did
not decrease. These are device-wide sampled maxima and runtime
allocator reports with different boundaries, so do not subtract them
to assign precise per-module usage.

[Eight-panel timings, resource samples and correctness receipt](../../benchmarks/results/20261214-ie026-a15/a15-eight-fresh.json)

## Sixteen-panel physical qualification with retained artifacts

A second session used a verified 1,881-file seed from the successful A15
fresh run under the same boot, PCI order, model/image and executable
profile identity. All 16 independently submitted brackets passed
the archived controls, including 576 packet and 4,256 projection
records across both ranks. The policy order included consecutive
same-policy panels and switches in both directions. The earlier
pilot's GPU reset did not recur in the eight- or sixteen-panel trials.

The session measured 565.83 seconds, 35.36 seconds wall per valid
bracket, 10.63 seconds lifecycle excluding requests and drain, and
101.8 valid brackets/hour. This includes 78.45 seconds for verified
restoration and 19.31 seconds of submission idle. The result is
approximately 5.12x the 181-second separate-lifecycle reference
and reaches the directional 30–36 second wall range. The eight- to
sixteen-panel comparisons change both panel count and artifact
warmth. Same-identity HTTP startup reached 41.04 seconds versus
109.86 seconds in the fresh arm. The engine profiling, KV creation
and warmup bundle fell from 51.05 to 4.44 seconds. A separate
uninterrupted timing counter cannot identify individual warm cache
hits or async DMA.

Warm sampled research VRAM reached 17.88 GB per device during
brackets, and the unchanged restored endpoint reached 26.26 GB per
device. Host swap-free samples remained effectively constant, and
the original endpoint passed health and a terminal streaming smoke.
The separate output restoration deliberately preserves the original
configuration and can cost about 78 seconds even after research
startup has sped up. Bypassing readiness or assuming both full
profiles fit concurrently is outside this result.

[Sixteen-panel timing, artifact seed, resource and correctness receipt](../../benchmarks/results/20261214-ie026-a15/a15-sixteen-retained.json)

The 78.45-second sixteen-panel restoration took 74.60 seconds from
Docker startup to HTTP readiness on the original experimental image.
Its ranked model-load timers were both about 47.13 seconds
(19.23 GiB reported each), while the engine profile, KV creation and
warmup bundle reported 9.53 seconds, including 0.11 for compilation.
Process launch, readiness detection and required smoke/stream together
account for only the remaining 3.85 seconds outside the observed
Docker-start-to-HTTP interval. Faster HTTP polling cannot materially
reduce a roughly 78-second restore. Keeping the original profile
resident alongside the full research profile would require roughly
44 GB per GPU based on separately observed peak samples, exceeding the
34.21 GB physical budget. The measured safe route is to amortize
restoration across compatible research panels and keep the exact
health/streaming contract.

## Compact profile and bounded coexistence

The compact eager TP2 profile reduced the configured context from
131,072 to 16,384 and the explicit FP8 KV allocation from 2.5 GiB
to 1 GiB. It retained the two sequence slots, 2,176-token block,
4,352 batched-token limit, DFlash2 width three and the frozen output
conditions. The runtime reported a 44,923-token cache. Four separately
submitted brackets matched all archived wires, packets, decoder,
verifier and projection evidence. The scoped trial did not probe
long-context capacity boundaries.

Compared with the fresh full-profile A15 run, sampled steady
research VRAM without the sidecar fell from 18.02 GB to 16.40 GB
per R9700, approximately 1.50 GiB per card. The compact settings
changed the cache identity as expected and used a fresh namespace.
The whole four-panel compact trial took 340.79 seconds including
the separate operator warmup and original endpoint restoration.
Use it to save memory for the existing short controls, with the
16-panel retained full profile as the measured throughput point.
No compact retained or 16-panel compact rate was measured.

An isolated GDN probe on PCI 0000:03:00.0 ran once alone after
warmup and once while Qwen4 executed an archived replay bracket.
The independent operator outputs and reference comparisons matched
byte-for-byte. All 3.63 seconds of the co-resident probe overlapped
the bracket. The operator took 3.05 seconds alone. The same Qwen4
replay bracket took 24.96 seconds without the probe and 25.52
seconds with it. Sampled VRAM during overlap reached 16.62 GB on
the shared GPU and 16.40 GB on the other. This is one bounded
feasibility comparison and does not support a stable interference
estimate or full-model co-residency. Both research processes were
gone and the original image, health, streaming and lease release
were independently verified at exit.

A second full TP1 Qwen4 instance would exceed the available per-card
headroom based on its checkpoint weight budget before runtime
allocations. Multiple independent small model presets could consume
less, but no evidence in this campaign shows they improve the Qwen4
research critical path. Keep isolated CPU/operator checks as the
first companion workload. Admission and resource profiles for
independent model lanes remain unqualified. No production changes
were made.

[Compact profile, isolated/co-resident receipts and recovery](../../benchmarks/results/20261214-ie026-a15/a15-compact-coexistence.json)
