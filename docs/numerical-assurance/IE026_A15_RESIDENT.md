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
