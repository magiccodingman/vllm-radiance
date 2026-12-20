# Timestamp divergence narrows to layer 3

RAD-DOT-TSTAMP-004 reused the frozen target-only witness and Q-only candidate
with stock K from !80 at c1dafe15342435a72e0a58d91b1cc3c5af12baab. On ai-deploy,
one sequential experimental lease ran two probe-off repetitions per arm, one
traced repetition per arm, and one shortened-Key perturbation. Timestamp's
forced history, six committed tokens, wire text and 10,880-token device-cache hit
were verified. Both traced primary arms reproduced their own probe-off logits,
both vocabulary-head inputs and owner-relative scheduler geometry. Both
probe-off arms reproduced the earlier experiment exactly.

At position 12297 each primary arm matched across all 275 ordered observations
on both ranks. At 12298 the first differing observation was layer 3's MLP
input, after the post-attention HyperConnection combine-and-mix. Layer 3's
attention input and output were bit-identical. The first 55 observations matched
on both ranks. Layer 0's recurrent entry state matched at that position.
Convolution-state entry was only recorded for the mixed path and cannot be
compared to solo.

With Key's prefill reduced from 1,417 to 1,161 rows by removing the last 256
prompt tokens, the focal position still first differed at the same boundary.
The mixed MLP-input digest at that boundary was identical across the two
peer lengths. Downstream vocabulary digests differed between those lengths.
This is a single traced perturbation, with no shortened-peer probe-off repeat.
The schedule proves Timestamp had one row and Key occupied the intended
prefill in each mixed arm.

The source bracket spans layer 3's attention-produced residual and injection
through its MLP HyperConnection. The residual and injection on entry to
the MLP HyperConnection were not independently captured, so this does not
identify a specific internal arithmetic operation or prove a kernel choice.
The retained layer-1 attention HyperConnection also contains a
witness-dependent single-row control. Both primary probe-on runs matched
probe-off at the strict vocabulary gate, but the instrumented intermediate
trace still inherits that control.

A focused next comparison should use a read-only observer for the three
layer-3 MLP HyperConnection operands (residual, injection and attention output)
and the observed dispatch branch. If all operands match, replay the first
differing combine/mix sub-operation with identical checkpoint-backed operands
at the observed one-row and mixed shapes. The source has distinct skinny and
large-batch paths when the two-stage implementation is enabled. The paths
actually used in this run were not directly observed.

Reanalyze using the shared native owner, history and schedule utilities via
`assess_trace.py` from this directory, with the conformance source in
`PYTHONPATH` and access to sealed receipts. The exact scratch leaf is
`qwen4-phase2-9hTy70hW/rad-dot-tstamp-004-GyLx87EA` under the Qwen4 qualification
scratch directory. It preserves the launch arguments, scripts, manifests and
full ordered trace. The committed result summarizes digests and geometry.
The strict mixed gate still fails. No broad performance or natural run
was executed.

The lease exited 0 and released its lock. The original experimental service
returned HTTP 200 and passed inference, smoke receipt SHA-256
9e7780f98bb37cd260cb2a8faa3c9b707447dec49a06ac60d51c2a51b5c9659d.
The memory watchdog remained clear, with 37434728 KiB minimum available RAM
and 0.54 peak full memory PSI avg10. CPU tests passed 253/253 and
control-plane validation passed.
