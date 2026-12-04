# RDNA4 upstream qualification

The comparison starts at Radiance main `6bc98ed78541db19d394fe9cd73fd4d910c1a7a3`,
with vLLM 0.34.0, AITER 0.1.26 and two Radeon AI PRO R9700s. The
workstation test servers are isolated on loopback. GPU 0 drives the desktop.

## Qwen3.5-35B-A3B Quark experts

[Josef Kuepker's GGZ14 PR 21](https://github.com/GGZ14/vllm-mxfp4/pull/21)
demonstrated an AITER W4A16 route on gfx1201. The adaptation uses vLLM 0.34's
existing Triton expert class, weight interleave and kernel oracle with a
Quark-specific device and SiLU check. It targets the 2048-hidden, 512-expert-width,
256-expert, top-8 Qwen3.5 geometry. Stock dispatch selected W4A4 emulation;
the new path keeps the packed MXFP4 weights and uses BF16 expert activations.
The dedicated Compose profile enables it for TP2 and retains the stock path
as a control through `RADIANCE_QUARK_MXFP4_MOE=0`.

Matched serving runs used AMD checkpoint revision
`2e19c6576db91e5d5a93455415619262218bf8a1`, TP2, Triton attention, FP8 KV,
8K context, four configured sequences and a 63% VRAM budget. Both arms ran
the same seeded requests, with two decode repetitions at each concurrency.

| Decode concurrency | Stock W4A4 emulation | Native W4A16 |
| --- | ---: | ---: |
| 1 | 9.76 tok/s | 66.72 tok/s |
| 2 | 18.53 tok/s | 82.41 tok/s |
| 4 | 37.75 tok/s | 218.67 tok/s |

These are aggregate output rates for the measured workload. All eight fixed
greedy continuations completed with matching lengths. Their text differed,
which is a quality and reproducibility boundary for the precision change.
The scoped, tuned backend passed 12 comparisons to an independent FP32 expert
reference across TP1 and TP2 rank widths and 1 to 4,096 tokens per rank. The
largest relative error was 0.293%. With `RADIANCE_QWEN_AUTO_TOOL_GRAMMAR=1`
and `RADIANCE_QWEN_INT64_BOUND_COMPAT=1` explicitly enabled, the native model
passed 30/30 sampled tool-schema attempts and 40/40 open-object wire cases.

Both lanes completed four simultaneous 8K requests. The final native lane's
median time to first token was 8.63 s versus 2.65 s for stock, with zero native
KV preemptions. A capacity-only comparison measured 12.89 s with stock AITER
tiles and 10.22 s with narrower tiles on the same native path. This profile
favors decode throughput. Stock dispatch had lower latency on the long-prefill
wave. GPU 0 had at least 3.71 GB free in the final timed run.

See [the machine-readable qualification receipt](../../benchmarks/results/20261203-rdna4-upstream-qualification/summary.json)
for run identities, per-repetition measurements, and input and evidence hashes.

## Multi-block GDN prefix resume

[GGZ14 Codeberg PR 57](https://codeberg.org/ggz14/radiance-vllm-mxfp4/pulls/57)
identified stale recurrent state when the first prefill step after a prefix
hit crosses multiple blocks in that fork's lazy-materialization kernel. The
test case transfers to Radiance's hybrid cache. The upstream kernel repair
targets a path absent from this build.

The release and upgrade profiles now include `gdn-prefix-resume-live`.
Run it against the Qwen3.8-27B Quark MXFP4 hybrid model with TP2, FP8 KV,
R4D attention, prefix caching and `--enable-prompt-tokens-details`. Use
the effective hybrid prefix block size from the serving run and a prefill
budget that admits at least two blocks plus 11 tokens. For the recorded geometry,
launch the isolated server with
`--custom-histogram-buckets '{"iteration_tokens":[3199,4096]}'`. The run used
a 1,600-token block and a 4,096-token budget, with an 8,192-token context.
The model advanced to an unaligned suffix after an independently salted
3,200-token cache hit. All three warm continuations matched the cold output
text, finish reason and generated token IDs. The cold and primer requests
each reported zero cached tokens. The engine iteration histogram confirmed
exactly one multi-block step in every resumed request. Iteration logs
recorded the 3,200-token first resumed prefill followed by the tail.

Keep the cold, primer and resumed receipts. A wrong expected block size
fails the gate even if the generated text matches.

## Dependency and kernel decisions

- StillDeadcode's maintained Radiance 2.4.1 leaves the imported GDN scan
  source unchanged. Its updated paged attention replaces our FP8-KV entry
  points with INT8-KV variants and adds standalone tree verification.
  Retain the existing source pin and qualify those changes independently
  if the KV format or verifier changes.
- The AITER FlyDSL attention updates cover contiguous Q/K/V, so their
  results do not establish a benefit on the paged R4D backend. The new
  BF16 AITER MoE path is a separate checkpoint lane.
- XGrammar 0.2.9 passed the installed compact-whitespace, speculative
  termination, Qwen open-object and Qwen grammar compiler regressions in a
  no-GPU dependency probe. The tested vLLM 0.34 package declares XGrammar
  0.2.8 exactly. Keep that pin until a coordinated dependency qualification.
- GGZ14's multi-query split-KV patch targeted an older Triton attention
  backend. The installed vLLM 0.34 already allocates split-KV scratch per
  verification token and dispatches multi-query split-KV up to eight query
  tokens under geometry and masking checks. Retain the installed
  implementation from [vLLM PR 56148](https://github.com/vllm-project/vllm/pull/56148).
