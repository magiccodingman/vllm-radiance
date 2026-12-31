# Forced-history quality checks

Use the Muse tokenizer from the [G32 setup](README.md). The scripts require Python, tokenizers and NumPy. Set RAD_TOKENIZER_ROOT and run the generator in an empty directory. It creates three synthetic JSONL files and a manifest. Compare that manifest byte for byte with the tracked copy before use.

```bash
scripts="$PWD"
mkdir quality
(cd quality && python3 "$scripts/quality_inputs.py")
cmp quality/quality_manifest.json quality_manifest.json
```

| Split | File | Documents | Tokens including answers | Scored targets | Tasks |
| --- | --- | ---: | ---: | ---: | --- |
| Calibration | calibration.jsonl | 15 | 3,945 | 450 | Sensor summaries |
| Development | development.jsonl | 36 | 9,941 | 1,001 | Dispatch log to XML, SQL, weighted means |
| Validation | heldout.jsonl | 85 | 25,596 | 4,820 | Arithmetic, Python, tool calls, agent handoffs, bulletin retrieval |

Use calibration only for fitting. Select parameters on development and freeze the candidate and controls before opening validation scores. Generation rejects shared task labels, source IDs, exact tokenized prompts or exact tokenized answers across splits. These are templated synthetic cases with repeated structures within tasks. Their token counts do not measure independent sample sizes. The cases test forced predictions and do not establish task success, natural generation quality or long-context capacity.

Record each arm with the same model, tokenizer and dense KLD setup as in the G32 README. Set kld-corpus to the chosen JSONL and kld-record to a fresh directory per arm. Preserve separate launch receipts for model digest and effective KV, TP and scheduler configuration. Cache metadata only identifies the model by path. Run this CPU comparison after all recordings finish, substituting the actual cache directories.

```bash
python3 quality_score.py --manifest quality_manifest.json quality/development.jsonl \
    data/dev_bf.kl data/dev_candidate.kl > dev_comparison.json
python3 quality_score.py data/klinputs data/{bf,int8,gb,gi2}kl.kl > mrcr_comparison.json
```

The scorer checks the full token stream, corpus checksum, row layout and cache sizes. It uses the last assistant-to-user marker to separate the answer. A row at position i predicts token i+1. KL is directional in nats over the vocabulary using FP16 tails with FP32 top entries restored and renormalized. Top-1 agreement compares the two reconstructed argmaxes. Top-1 correctness compares to the actual next token. Mean NLL uses the recorded FP32 next-token loss checked against the restored distribution before normalization. Delta NLL is test minus reference on the same targets. Results include SHA-256 hashes and aggregates without raw prompts or token IDs.

[Historical MRCR comparison](quality_mrcr.json) uses four previously recorded 192-row tails. Source 8.316 had 58 answer targets and 134 pre-answer targets. The other three tails were entirely inside their answers. Interpret the 634 answer targets separately from the 134 pre-answer targets. These historical diagnostics are outside the three synthetic splits.
