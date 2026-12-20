# PREFIX-PRODUCER-ARITHMETIC-001

**Status:** Reproduced on the guarded Qwen4 AMD Quark MXFP4 TP2 eager
fixture on dual gfx1201, with FP8 device KV. Strict cached logprob parity
is still open.

## Signature

A fresh 2,177-token prefill fills one 2,176-token hybrid prefix block.
An unmarked request reuses the block and returns the same token IDs, text
and finish reason as the equivalent stock arm, with a logprob difference
starting at the first output token. Repeating either matched consumer
reproduces its own result exactly. Stock also shows a cold-versus-resumed
logprob difference. Use matched cache-hit consumers when isolating
producer arithmetic.

## Current evidence

- The [matched controls](../../benchmarks/results/20261208-ie-026/qwen4-certified-cache-matched-consumers.json)
  establish stable stock and certified consumer outputs at the same hit size.
- The [page trace](../../benchmarks/results/20261208-ie-026/qwen4-cache-depth-fidelity.json)
  binds the scheduler checkpoint to the restore-source page on each rank.
  All sampled writes and reads match within their arm. Across arms, layer 2
  matches, and layers 4, 24 and 38 differ.
- The [layer-3 trace](../../benchmarks/results/20261208-ie-026/qwen4-cache-qsa-fidelity.json)
  first differs at the sampled packed QKV output with exact inputs. Sampled
  selector rows match. Attention output differences reach the block boundary.
- The [projection isolation](../../benchmarks/results/20261208-ie-026/qwen4-cache-projection-isolation.json)
  gives distinct results for QKV-only, GDN-only and combined certification.
  Both single-projection arms independently change the stock wire.

## Diagnostic and qualification boundary

Use `check_qwen4_packaged_cached_marker.py --certified-producer
--matched-consumers` on the pinned isolated fixture with fresh salts for
each producer. Check exact same-arm repeatability and compare stock and
certified consumers only after matching cache hits. The
`stage_cache_page_observer.py` observer adds device fingerprints. Grade
them only after observer-on/off wire equality. A page hash alone does
not prove which allocator generation supplied the page. Use the shared
state-lineage verifier when the experiment also captures allocation
and ownership events.

Keep the certified cache producer experimental. Stock-wire equivalence
requires evidence that both projection effects are resolved at the
consumer; an independently qualified canonical path must bind producers
and consumers to the declared arithmetic. The evidence here is limited
to this fixture. It does not establish host or NVMe restoration,
speculative verification parity, or a serving performance benefit.

The [marked-consumer reuse check](../../benchmarks/results/20261208-ie-026/qwen4-marked-producer-reuse.json)
preserved all prior unmarked wires. With either producer, the marked
consumer hit 2,176 tokens, matched its own unmarked consumer and repeat
across all response fields, and added no certified projection receipts.
The stock and certified producer consumers still differ from one another.
The marker therefore does not erase or add to the producer effect on this
fixture. This qualifies the measured bypass behavior only. It does not
establish interchangeable cache contents or parity across producer modes.
