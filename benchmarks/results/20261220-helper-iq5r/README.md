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
