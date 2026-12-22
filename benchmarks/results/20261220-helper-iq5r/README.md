# Stage 2B — IQ5R single-card performance screens

Workstation PCI 0000:18:00.0 only. Use [Stage 2 identities](../20261219-helper-tp1/README.md)
and the [preview launcher](../../../upstream/iqr-preview/run-tp1.sh).
All observations are experimental. Throughput includes prefill unless
labelled decode. No model or serving default changed.

## Two concurrent 128,000-token requests

At 5849c619 run `bash upstream/iqr-preview/run-tp1.sh agents 3 2048`.
FP8 KV, 4 GiB, DFlash2 width three, full decode graphs and direct
io_uring. Two independent random histories each have 127,488 input
tokens and 512 generated tokens with EOS ignored. Immediate repeat
reuses identical histories. [Raw results](agents128.rows).

| Phase | TTFT seconds | Both decoding seconds | KV peak | Pair wall seconds | Aggregate output TPS |
| --- | --- | ---: | ---: | ---: | ---: |
| Fresh | 96.13 / 130.72 | 2.36 | 89.4% | 134.71 | 7.60 |
| Repeat | 1.34 / 1.48 | 5.35 | 91.1% | 6.86 | 149.22 |

Both waves finished without preemption. Each repeat reused 126,208
tokens. Both decoding seconds sum engine steps entered with two running
requests that already produced output. This measures scheduler overlap,
not physical GPU kernel concurrency. Fresh per-request decode was
13.8 and 128.1 TPS as the first turn overlapped the second prefill.
Repeated decode was 92.6 and 95.5 TPS. Both waves accepted 765 of 780
proposals. Random prompts are a capacity screen, not realistic draft
acceptance. First-use compilation and host I/O pressure affect cold
timing. Two requests fit in this trial. Sustained limits are open.

## Four branches with 112,000 tokens in common

At 74c56d50 run `bash upstream/iqr-preview/run-tp1.sh shared 3 2048`.
[Raw results](shared128.rows). One prime with a private suffix, four
new 128,000-token turns with distinct tails, then four turns with each
last 512 prompt tokens replaced. Same total length and output reserve
as the two-request test. The single prime took 66.86 s separately.

| Four requests | Prefix hits in tokens | Peak decoding | All decoding seconds | Preemptions | KV peak | Aggregate wall TPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| First branches | 0 for all | 2 | 0 | 2 | 99.4% | 13.46 |
| Follow-up | 110,976 for three and 126,208 for one | 4 | 4.60 | 0 | 92.2% | 78.23 |

Four simultaneous decodes are possible in this warm case. Do not size
four independent 128K sessions from this. With default retention zero,
vLLM 0.35 keeps replay and learned shared junction states. The initial
prime ends beyond the future junction. The later hits align to 51
and 58 blocks of 2176. Test periodic retention before proposing a
custom cache repair. See vllm/config/cache.py and the reachable
boundary mask in vllm/v1/core/single_type_kv_cache_manager.py.

The [default width-five failure](width5-default.txt) used 2176 with
a 12-token QSA ring. Retry with the width-seven layout of 2304.

## Speculative width and draft precision

On GPU 1, use `bash upstream/iqr-preview/run-tp1.sh panel WIDTH 2048`
and prefix the final arm with `IQR_FP8_DRAFT=1` at 24e8df75. The last
arm uses the stock BF16 checkpoint and online fp8_per_tensor on the
draft only. The [dispatch log](fp8draft7.txt) identified 31
ROCmFP8ScaledMMLinearKernel projections. The selector hidden projection
and embeddings stayed BF16. Model loading used 23.82 vs 24.05 GiB.
No separate checkpoint was written.

| Draft | Block | C# wall TPS | C# drafts | Review wall TPS | Review drafts |
| --- | ---: | ---: | ---: | ---: | ---: |
| [BF16 three](../20261219-helper-tp1/iqr-panel3.rows) | 2176 | 91.2 | 235 | 91.8 | 174 |
| [BF16 five](width5.rows) | 2304 | 124.8 | 192 | 102.5 | 135 |
| [BF16 seven](../20261219-helper-tp1/iqr-panel7.rows) | 2304 | 145.7 | 150 | 108.2 | 132 |
| [FP8 seven](fp8draft7.rows) | 2304 | 131.1 | 143 | 105.8 | 123 |

One panel each at 8K max, FP8 KV 2.5 GiB and no HC patch. BF16
seven remains the first coding candidate. Both FP8 outputs reached
the same limits (768 and 512). Fewer proposals did not yield a faster
end-to-end request. The width-three cache layout differs. Verify the
effect with device events under the faster HC configuration before
attributing it to draft math.

### Periodic retention with the same 4 GiB

`bash upstream/iqr-preview/run-tp1.sh periodic 3 2048` at 24e8df75 retains
an extra state every 34,816 tokens (16 scheduler blocks). [Results](periodic128.rows)
versus the four-branch run above. The prime took 62.92 s.

| Four requests | Time to complete (s) | Peak decoding | All decoding (s) | Preemptions | KV peak | Wall TPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First branches | 42.18 | 4 | 4.12 | 0 | 97.8% | 48.55 |
| Follow-up | 131.81 | 2 | 0 | 2 | 99.4% | 15.54 |

The first wave hit 104,448 tokens three times and 110,976 once.
Two follow-ups hit 126,208 and two reported zero. Both schedules
preempted twice in total. Together the two waves took 173.99 s versus
178.30 s for the default. Reject a blanket retention change. Larger
KV allocation is a separate trial. Draft counts differ even on the
prime, so these comparisons do not establish token-level parity.

### Direct Engram reads

Run from the checkout with D pointing at the prepared TP1 scratch
directory and M at the IQ5R directory. No GPU needed.

```bash
set -e
echo "229d60195cccdee8eddfd16d11449e07d409194af33c56111fcf78d83313a6d0  $D/ring.json" | sha256sum -c -
docker run --rm --network none --security-opt "seccomp=$D/ring.json" --user "$(id -u):$(id -g)" -v "$M:/models:ro" -v "$PWD/upstream/iqr-preview:/preview:ro" --entrypoint python sha256:45227477f526e555e94bffcaef85ed13ef624dd414d0255da29b9cc8aa7e42ef /preview/check_reader.py >$D/reader-2b.log
grep -c '^IQIO' $D/reader-2b.log
```

[36 measurements](reader.rows) across 16, 128, 1,024 and 8,192
sorted random 128-byte rows of the real IQ5R table. Each size had one
warm-up and five measured batches. All configurations returned the
same digest for each size and reported their requested backend.
At 8,192 rows the two pass medians in ms were 90/422 (16 workers,
depth 16), 237/369 (4/16), 126/132 (8/16), 147/213 (4/32) versus
1,032 for the single pread pass. At 16 rows, 8/16 gave 2.45/5.17 ms
versus 37.20 for pread. Keep io_uring. Consider 8/16 for larger
prefills. Shared workstation storage during model load, large variance
and synthetic offsets preclude a serving speedup or a default change.

### In-process agent and tool screen

At 0ae97134, run `IQR_HC=1 bash upstream/iqr-preview/run-tp1.sh service 7 2048`.
[Receipts](service-bf7.rows) use IQDRAFT, IQWORK and IQTOOL labels
followed by JSON. FP8 target KV 4 GiB, 16,384 max, eight scheduler
slots, BF16 draft, HC #74287 enabled. Timings include rendering
through final output, excluding model startup and HTTP.

Eight submitted coding tasks reached 196.5 aggregate output TPS.
Only four decoded simultaneously. Four first tokens arrived at 0.16 s
and the rest at 5.02–6.24 s. Even one short coding request used 20.6%
of the scheduler pool. Four used 82.4%. The first C4 wave included
Triton compilation, so its TTFT is a cold-shape observation.

For four reviews with a common generated C# source file (7,806–7,808
input tokens), two initial requests and all four follow-ups hit 6,912
cached tokens. Completion took 23.63 s then 7.44 s. First-use compilation,
different suffixes and generation lengths confound a pure reuse ratio.
Both schema requests returned valid JSON matching the issue enum.
First-use and warm TTFT were 615 and 152 ms. The native parser recovered
the expected run_tests call and CounterTests suite. The reply named both
fixture failures. This exercises a simulated response with no external
execution. It does not qualify streaming or server endpoints.

### Scope decisions from the pinned runtime

- Full width seven occupies the original eight-token DFlash2 block
  including its anchor. Check the graph events and draft counts before
  increasing capture bounds. In vLLM 0.35
  `v1/worker/gpu/spec_decode/dflash2/speculator.py` has acceptance
  prediction, but that alone does not permit adaptive verification.
  `v1/worker/gpu/spec_decode/adaptive_verification.py` checks target
  metadata via `v1/worker/gpu/attn_utils.py`. Both
  `models/qwen4_exp/common/qsa.py` and `qsa_indexer.py` declare
  UNIFORM_BATCH without a variable-query replay bound. Keep fixed
  widths until variable-length target graphs are supported.
- #74920 restricts causal dense prefill to BF16 cache. Its warmup
  allocates queries in cache dtype. Applying that unmodified to byte
  storage would also need FP8 quantization dispatch and matching scales
  in unified_attention. Keep the preview guard. The standalone I8
  cache has different page and scale semantics from vLLM QSA. No
  INT8 alias, host KV restore, expert offload or fallback to CPU weights.
- Retain the neutral GDN scan result from Stage 2. The loaded engine
  reports all-R4D GDN prefill. A change to an upstream fallback is
  insufficient evidence of a gain on this route.

### Same target, different draft precision

Run `IQR_HC=1 IQR_FP8_DRAFT=1 bash upstream/iqr-preview/run-tp1.sh work 7 2048`
at 0ae97134. [FP8](work-fp7.rows) and [BF16](service-bf7.rows) use
identical prompts and engine settings through C8. Timed coding uses
768 output tokens. Device event counts differ from draft statistics
because boundaries and counters cover different parts of the engine.

| Draft | Timed coding wall TPS | Proposals / accepted tokens | Proposal ms mean | Target replay ms mean | Review wall TPS | C8 wall TPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 139.5 | 146 / 622 | 2.531 | 21.684 | 94.8 | 196.5 |
| FP8 | 149.6 | 139 / 630 | 2.760 | 22.995 | 90.3 | 221.3 |

FP8 did not reduce per-proposal time. Each coding repeat reproduced its
own text digest but the two configurations generated different text.
C8 reached four simultaneous decoders in both. First-use compilation
hit BF16 first coding and C4. Do not attribute the C4 gap to precision.
Keep BF16 for the next integrated tests. The small share of proposal time
and unchanged concurrency make another mixed-precision sweep low value.

### IQ5R expert routing

At e389de55 use [the transport build](../../../upstream/iqr-preview/README.md)
then `bash upstream/iqr-preview/run-tp1.sh transport`. [Raw GPU events](transport.rows)
in application order torch, scatter, both. Each value averages two
20-replay graph timings on the layer-22 routed experts including sorting,
projection, protected experts and reduction. Router logits and the
parallel shared expert are excluded. Synthetic activations and top-eight
routes with real checkpoint weights. Units are microseconds.

| Rows | PyTorch | Native scatter | Native scatter + gather | Differing BF16 elements vs PyTorch, both |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 149.9 | 109.2 | 91.8 | 0 |
| 8 | 383.3 | 337.4 | 314.9 | 0 |
| 32 | 828.4 | 775.4 | 707.8 | 4 |
| 64 | 1015.6 | 973.2 | 910.4 | 6 |
| 128 | 1184.6 | 1150.3 | 1061.2 | 16 |
| 2048 | 3290.9 | 3288.6 | 2290.4 | 212 |

All six geometry checks passed stable permutation, offsets, inverse
mapping and replay under reversed, collapsed and restored IDs. Scatter
alone matched PyTorch exactly throughout this test. Combined routing
saves 30.4% at 2,048 rows and 17.8% at eight, with a maximum expert
relative L2 of 1.55e-5 (rounded up). A changed reduction is experimental
and remains opt-in. Do not conflate isolated savings with decode TPS.

### Four shared 128,000-token histories without preemptions

At f525d864 run `IQR_MORE_KV=1 bash upstream/iqr-preview/run-tp1.sh periodic 3 2048`.
[4.5 GiB](periodic45.rows) changes the allocation from the
[4 GiB trial](periodic128.rows) with the same periodic retention and
328,576 context limit. No HC or native transport. Observed approximately
30.91 GiB total card use during prefill. Prime cost 51.81 s separately.

| Wave | TTFT range (s) | All four decoding (s) | Peak KV | Preemptions | Wall (s) | Aggregate TPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Branches | 16.09–32.67 | 3.74 | 86.7% | 0 | 37.71 | 54.31 |
| Follow-up | 1.10–2.10 | 4.68 | 86.2% | 0 | 8.43 | 243.08 |

All four follow-ups hit 126,208 tokens. Duration for the two waves
after priming fell from 173.99 to 46.14 seconds. The follow-up avoided
two preemptions. This is a candidate for a shared repository with
short edits. Four independent 128,000-token contexts are unproven.

### Integrated native expert transport

Use the same image and workload at 428a9392. Set `IQR_HC=1` and
`IQR_TRANSPORT=both` before `bash upstream/iqr-preview/run-tp1.sh service 7 2048`.
For width three also set `IQR_MORE_KV=1` and change 7 to 3.
[Width seven](service-native7.rows) and [width three](service-native3.rows)
use BF16 drafting, 16,384 max length, eight slots and FP8 KV.

| Workload | PyTorch W7, 4 GiB | Native W7, 4 GiB | Native W3, 4.5 GiB |
| --- | ---: | ---: | ---: |
| Timed C# wall TPS | 139.5 | 136.5 | 118.4 |
| Target replay ms mean | 21.68 | 18.67 | 16.18 |
| C# review wall TPS | 94.8 | 110.9 | 89.9 |
| Two counters wall TPS | 133.6 | 151.7 | 176.5 |
| Eight counters wall TPS | 196.5 | 169.2 | 216.4 |
| Eight counters peak decoding | 4 | 4 | 8 |
| Eight counters all decoding (s) | 0 | 0 | 4.91 |
| Repeated four-request review wall TPS | 137.7 | 206.0 | 171.7 |

Native W7 needed 170 proposals on the timed coding case versus 146
for PyTorch W7. Text differed. The event improvement alone was
insufficient to speed up the request. W3 changes width, block size
and allocation together. At C8 its peak cache usage was 74.9%, TTFT
p95 3.30 s including first-shape compilation and peak sampled VRAM
30.28 GiB. W3 and W7 passed both JSON checks, called the requested
fixture, named both failures and ran without preemption. No adaptive
policy, latency SLO or general text equivalence is inferred.

### Five shared agents

At ff2bf026, `IQR_MORE_KV=1 bash upstream/iqr-preview/run-tp1.sh five 3 2048`.
[Receipts](five.rows) use default retention and prime just the 112,000
common prompt tokens plus 512 output tokens. This changes the prime,
retention, number of requests and private suffix seeds versus periodic.
Treat this as a boundary test. The prime took 61.61 seconds.

| Wave | TTFT range (s) | All five decoding (s) | Peak KV | Preemptions | Wall (s) | Aggregate TPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Branches | 12.14–32.52 | 4.57 | 94.6% | 0 | 38.31 | 66.82 |
| Follow-up | 3.61–14.88 | 6.76 | 94.6% | 0 | 21.87 | 117.07 |

All five branches hit 110,976 tokens. Three follow-ups hit 126,208
tokens, two 110,976. Five is a measured short-run boundary, with little
cache headroom. Prefer the four-branch periodic profile for follow-up
latency. Neither result supports five independent 128,000-token prompts.

### Scatter only

At ff2bf026 use `IQR_HC=1 IQR_TRANSPORT=scatter bash upstream/iqr-preview/run-tp1.sh work 7 2048`.
The [scatter panel](work-scatter7.rows) reproduced 20/20 text digests
from the corresponding [BF16 reference](service-bf7.rows), including
warm-up and repeat cases. This is sampled text equality only.
Mean target replay was 38.22 ms versus 21.68 ms for the reference
on timed coding. Wall TPS fell to 96.3 from 139.5, with the same
146 proposals. C8 reached 189.9 versus 196.5. The late run was
unbracketed on a shared workstation. No specific cause is assigned
and isolated routing savings do not justify enabling this path.

### Handoff

[Measured profiles](profiles.json) point to their full input receipts.
Use the [catalog](../../../docs/diagnostics/IQ5R_TP1_PERFORMANCE.md)
for selection. No production switch, checkpoint change or merge.
If TP2 becomes available, validate both rank slices, packed/protected
expert ownership, collective output, draft placement and device KV
accounting first. Compare one coding burst, two unrelated 128k agents
and the shared follow-up with identical histories. Expand on actual
headroom. Do not extrapolate the one-card counts or assume linear
scaling. Reconcile with Builder's numerical work before promotion.
