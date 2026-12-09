# IE-013 experimental numerical contract v1

This research contract is separate from the original stock acceptance
reference. Freeze it before running a canonical candidate. Stock and the
QKV-only experimental arm remain independent comparisons.

## Descriptor and arithmetic

Pinned AMD MXFP4 Qwen4, image
`sha256:c5e8ef7c9626270a535bc5a55a8dcfff295c0d8f45e0d8b25e7212f992c919d5`,
TP2 gfx1201, eager, physical R9700 pair, BF16 activations, FP8 KV and
native disk Engram. In the bounded first candidate, use installed
`linear_batch_invariant` for bias-free, contiguous, two-dimensional
unquantized BF16 projections with matching rank-local weight K and widths
divisible by 128. Admit QSA QKV/output, GDN output and the full BF16
vocabulary. The invariant primitive uses an FP32 accumulation path and
a BF16 output cast. Preserve the installed TP collectives and rank order.
The stock-target QKV pin is disabled in both canonical arms.

Select one sparse profile on both sides for native paged BF16 queries,
FP8 K/V, 8x256 query heads, one KV head and width 2051. Use the
validated large geometry profile with 64-key tiles, a single split, and
two warps. Preserve canonical selector order, native unit scales and FP8
stores. No per-prompt or margin predicates. Unsupported admitted
descriptor shapes fail and are separately reported.

Preserve native recurrence, convolution, cache and accepted draft
transitions. Preserve established quantized MoE weights, scale semantics
and router/activation routes. Leave HC and router/shared experts on the
existing runtime pending evidence of an independently admissible route.
These are unqualified components until the forced/state checks pass.
Use unchanged native argmax and stable request replay with temperature
zero at the exact gates. Tie handling uses the installed implementation;
do not reinterpret a tied prediction as exact. For sampled assessment
compare empirical behavior under documented settings, without requiring
string identity across different RNG schedules.

## Frozen acceptance

1. Independent operator comparisons retain FP64-accumulated/BF16-rounded
   evidence and counterexamples. For unquantized BF16 real operands,
   require relative L2 <= 0.5% against this reference, finite outputs,
   no errored sample, and exact repeatability on admitted geometry/peer
   permutations. The tolerance screens stability without requiring
   different finite-precision algorithms to round every element alike.
   It cannot certify whole-model output. Existing quantized-path oracles
   retain their own precision contracts.
2. Exact full-logit hashes at every position admitted by the forced
   history check. Require matching accepted histories and authentic
   schedule/peer traces. Verify observable state and negative controls.
3. Natural original four-wave gate requires exact token IDs, text and
   finish for 8/8 target-versus-verifier and within-mode 4/4 in both.
   Report changed outputs versus stock separately, including if a new
   contract changes stock. Require exact parity and repeatability for
   every admitted expanded case before proposing qualification.
4. After passing strict original gates, run bounded held-out histories,
   concurrency and widths plus reasoning, tool and structured-output
   checks. Require every scoped functional check to pass and no
   systematic loss against stock on the small comparison. For sampled
   outputs compare task success and distribution summaries, and label
   small-sample uncertainty. No production-quality inference from this
   screen.
5. Record exact image/source, operator timing, whole serving latency and
   throughput, acceptance and resource scope. A failed strict original
   gate bars promotion and broader quality/capacity claims. One bounded
   combined attempt with authenticated evidence suffices to return at
   review when independent unsupported mechanisms remain.
