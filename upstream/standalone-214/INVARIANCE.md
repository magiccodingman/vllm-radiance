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

Status: investigation in progress.
