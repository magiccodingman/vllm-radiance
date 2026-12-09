# Qwen4 native forced-history diagnostics

Use [the diagnostic index](README.md) to select a witness and distinguish
controlled numerical comparisons from serving qualification.

IE-004 exercised the AMD Qwen4 Quark MXFP4 TP2 eager worker from image
`sha256:c5e8ef7c9626270a535bc5a55a8dcfff295c0d8f45e0d8b25e7212f992c919d5`
with 2,176-token cache blocks, FP8 KV, BF16 disk Engram and width-three
DFlash2. [The native receipt](../../benchmarks/results/20261206-ie-004/native-forced-history-raw-logits.json)
links the source hashes and exact coverage.

## Build a diagnostic overlay

With the conformance package on the Python path, invoke:

```sh
python -m qwen_r9700_lab.qwen4_worker_overlay PINNED_WORKER.py PATCHED_WORKER.py
```

The input is the exact Phase II diagnostic worker identified by the builder's
source SHA-256. This overlay is for a guarded, loopback-only eager diagnostic
container. Mount the sealed request plans owner-only and read-only under
`/ie004-history`. A plan holds the exact token prefix and forced suffix,
serialized with `diagnostic_contract.seal` and `write_private`.
Submit the explicit token prefix and request ID `ie004-<16 lowercase hex>`.
The completion engine appends its prompt index and request suffix. The
matching plan file is `/ie004-history/<16 lowercase hex>.json`. Use greedy
generation, one prompt per request and no grammar or pipeline parallelism.
Leave extra suffix tokens beyond the measured range for speculative proposals.
Run probe-off then probe-on in the same worker while drained. Place the
`raw-enabled` marker in the writable `/ie004-evidence` mount only for probe-on.

Raw logits are hashed before masking. Chunked prefill placeholder rows are
not forced. The adapter checks observed input IDs and advances drafts only
after the native sampler commits the expected IDs. Require complete unique
coverage of committed positions before comparing hashes. Raw observations
without verified finiteness support exact tensor comparison only, and forced
output equality is an execution control rather than a quality verdict.
Preserve source, image and checkpoint provenance with both receipts.

## Confirm operator signatures

- [Local vocabulary receipt](../../benchmarks/results/20261206-ie-004/native-forced-history-local-vocabulary.json)
  and [checkpoint replay](../../benchmarks/results/20261206-ie-004/checkpoint-head-shape-replay.json)
  distinguish the local projection from the TP gather. Invoke
  `python -m qwen_r9700_lab.qwen4_head_replay CHECKPOINT TARGET VERIFIER --rank RANK --position POSITION`
  in the pinned image on one R9700 with private read-only captures.
- [Sealed GDN receipt](../../benchmarks/results/20261206-ie-004/sealed-gdn-shape-replay.json)
  uses captured pre-reduction operands and exact rank weight shards. Invoke
  `python -m qwen_r9700_lab.qwen4_gdn_frames CAPTURE CHECKPOINT FRAME --rank RANK --execution IMAGE_SHA256`
  then `python -m qwen_r9700_lab.qwen4_gdn_replay FRAME --execution IMAGE_SHA256`.
  The sweep repeats a saved row as a controlled peer. It does not reconstruct
  the original live peer batch or prove recurrent/cache correctness.
- [Stock M1 forced candidate receipt](../../benchmarks/results/20261206-ie-004/stock-m1-head-forced-candidate.json)
  compares a guarded per-row call to the original installed head projection
  with the stock target and verifier. The diagnostic covers BF16, unquantized,
  eager M2–M4 projections on the tested route. It is not a production default.
