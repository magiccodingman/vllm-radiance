# IE-023 expanded exact parity gate

The pinned IE-022 parent is !99 `185d94e078679ba960dee1f0acec8db0b8285dad`.
The original immutable external oracle is the stock-solo Timestamp
history and Key peer authenticated by the !99 focal experiment.

The original position-12298 combined HC/GDN/shared gate-up control
remained exact at all six output positions. Expanding the intervention
to 12296–12301 failed. Position 12296 is the final row of a 1,417-row
prefill, not an isolated decode row. Replacing its projection changes
the original prefill reference. Both expanded arms moved away from the
original at all six output positions and changed the Key peer. Solo
and mixed still matched each other at 12296–12297, then diverged.
The first observed boundary at 12298 was layer 28 MLP output, followed
by layer 29 attention output at 12299–12301. Every armed GDN and shared
projection passed its independent direct M1 spot check in the widened
instrumented run. The clean version reproduced the widened failure
exactly, rather than improving parity by dropping observation.

The clean path removes per-projection timings, serial spot checks and
repeated weight fingerprint work in the already pinned image, retains
descriptor checks, and computes a canonical projection for the marked
row only. A pure single marked GDN/shared row avoids computing a
discarded stock projection. Mixed peer outputs keep their stock
projection. The HC path still needs the packed stock injection result.
These are diagnostic execution changes, not measured throughput gains.

Leaving positions 12296–12297 stock and intervening only at 12298–12301
restored all six Timestamp raw logits and both ranks' head inputs in
both execution modes. All seven layer-28 MoE trace boundaries shared
by the instrumented solo and mixed arms matched on both ranks. The
row-only HC control still changed the exact Key receipts. The request
retained authenticated forced tokens and 10,880 cached tokens.

The anchor-preserving variant keeps the existing complete low-rank HC
projection at 12298 and uses scoped projection for the later decode
positions. The packed injection retains the stock calculation. This
keeps the historical mixed geometry at the only 1,418-row position.
The position-12298 result is a control for the combined intervention,
including its original effect on peer projection rows.

The retried anchor-preserving lane reproduced the frozen solo Timestamp
and Key raw evidence at all six positions in instrumented and clean
execution. The first launch attempt exited before the panel because
its smoke check used the old container name. The stop/restore trap
ran, and the corrected launcher used a fresh container and lease.

The three forced-history receipts correspond to the AI Deploy Phase II
scratch runs `ie-023-window-5wip9GFS`, `ie-023-suffix-oGZVEcRS`, and
`ie-023-anchor-retry-GfsuhwqO`. Each contains the guarded launch scripts,
input SHA256 manifest and immutable private captures. Re-run
`assess_expanded_window.py RUN IE_022_FAMILY_RUN` with the conformance
package importable to derive the sanitized comparisons. Use the
existing `ie-003-experimental.lock` and restoration smoke for physical
reproductions. All three ran the installed image
`sha256:c5e8ef7c9626270a535bc5a55a8dcfff295c0d8f45e0d8b25e7212f992c919d5`
and the existing AMD checkpoint revision
`3a6923b99623cdad0d42ad68935a7fbc7d85cce5` in TP2 eager mode.

The natural eager panel reuses the four existing C# / JSON / arithmetic
witnesses from `check_qwen4_mtp_parity.py`, three trials each, 32 generated
tokens maximum, temperature zero and unique cache salts. It compares
prompt IDs, generated IDs, text and finish reason. The stock and clean
target-only arms matched all 12 corresponding trials. Both reproduced
their own outputs over all eight within-arm repeat comparisons. The
clean arm recorded 348 selected M1 forwards on each rank. No selected
forwards were recorded in the stock arm. This is a new held-out
target-only reference. The frozen Timestamp and Key oracle is retained
separately.

The first width-three eager speculative run also matched stock token
IDs, text, and finish reason in all 12 trials, with all eight repeats
exact. This run failed the independent dispatch gate. Rank 0 observed
139 fully selected M4 forwards and one M4 forward with three selected
rows. Rank 1 observed 138 and two, respectively. Both ranks observed
140 forwards. Do not promote this arm based on output parity alone.
The follow-up captures owner-relative verifier rows and absolute
positions so a rank mismatch can be tied to a concrete forward.

Per-forward instrumentation localized the replayed dispatch mismatch to
one extra rank-0 M4 frame for the fifth request at generated-history
offsets 31–34. The remaining event sequences aligned exactly after
removing that single frame. The initial harness retired the owner
marker immediately on HTTP return, so a trailing speculative forward
could see a different marker on each rank. Keep the full bounded panel
allowlist fixed from before the first request until the panel worker
has drained. Remove its marker during guarded runtime teardown before
reusing that directory. Compare complete rank traces, including
zero-selected owner frames, and retain only sanitized geometry and
owner-relative position evidence in Git.

The stable-allowlist width-three rerun passed 12/12 matched natural
generation trials, including 8/8 within-mode repeats. Both rank scope
digests matched over 159 recorded forwards, including 12 zero-selected
prompt frames, three M4 frames with three selected rows, and 144 M4
frames with all four selected. The last group includes trailing
verifier work, so these counts are dispatch evidence rather than an
acceptance-rate denominator.

The width-one lane used the same fixed allowlist, target, exact
comparison and FP8 draft, with verification width as the configuration
change. It passed 12/12 matched natural trials and 8/8 within-mode
repeats. The full scope fingerprints matched over 213 frames on each
rank, including 12 zero-selected prompt frames and 201 M2 frames with
both rows selected. Raw full-logit qualification remains specific to
the forced Timestamp/Key histories. These natural generations do not
qualify sampled decoding, graph capture, host cache restoration, or
unrestricted speculative correctness.
