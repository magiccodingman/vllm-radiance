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
