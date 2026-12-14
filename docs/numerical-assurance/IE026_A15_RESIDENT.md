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
