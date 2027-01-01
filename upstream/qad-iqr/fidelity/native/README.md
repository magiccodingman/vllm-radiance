# Native checks for the Muse fidelity campaign

Use the original comparison kit. Copy these scripts to review/native,
the parent source directory to source, the historical appgrade.py to the lab
root, the checked template to recipes/template.yaml, and pin the same
muse-false.jinja, patched Radiance binary, Muse plugin and kernel files as the
control. The runner assumes the two reserved devices at 03:00.0 and 06:00.0,
the prior lab directory structure, and the matching container image. Set
MUSE_LAB and the two operator-verified MUSE_DEVICE_0 and MUSE_DEVICE_1
hardware IDs before invoking it. No production endpoint is needed.
Only the isolated research server is started. TP1 uses the second device.

~~~sh
export PYTHONPATH="$PWD/source:$PWD"
# Research image with mounted checkpoints and original tokenizer
python source/render.py
python review/native/tasks.py render
PYTHONPATH=review:source python review/native/shards.py /old/IQ3R-plus.rad /models/k48.rad /models/priced_block.rad

# Reserved host, one example cell with its own new report directory
bash review/native/run trial1 "$BUNDLE" 15 2 timing 1
bash review/native/run trial2 "$BUNDLE" 0 2 history
bash review/native/run trial3 "$BUNDLE" 15 2 apps
python appgrade.py reports/trial3
python review/native/tasks.py grade reports/trial3
~~~

The shard test passes packed local planes and complete trellis runs through
the native libquant decoder. It compares the entire first and last runs of
both stacked parts, and three down-projection runs at the corresponding
column split. It cannot observe the in-engine device memory directly.
An earlier eight-row decode was rejected by the decoder. No partial-run
result is used.

The [extra panel](../evidence/native/render.txt) adds six C# repairs, six
reasoning items (two multilingual), four JSON tasks, four function calls and
four multi-turn retrieval questions. The expected output is never included
in the generation request. Use the existing networkless .NET grader for all
C# responses. A multi-turn prompt alone does not demonstrate cache reuse.

Measure an entire streaming wave with a common start barrier. TTFT measures
first nonempty text. Time per subsequent token divides remaining time by
the number of generated tokens after the first. Streaming events can carry
more than one token. Use only wave-level server counter differences under
concurrency. Acceptance divides accepted draft tokens by proposed draft
tokens. Hybrid lookup and neural proposals may share counters. A one-token
fixed-prefix API check controls history but cannot establish that the engine
actually ran a multi-token verifier.

[Decoder receipts](../evidence/native/cuts.jsonl) cover baseline, K48 and
the block-price model. For each artifact all 2,215,116,800 selected FP32
words from 104 matrices were byte-identical to slices of the unsplit
libquant result. The checks exercise the 10,240 / 9,728 split. The old
9,984 boundary fails the layout check as expected.

Use `bash review/native/series PREFIX BASE_BUNDLE TRIAL_BUNDLE timing`
for three paired rounds with alternating order. Use separate invocations
with history, apps and vision in place of timing. Timing uses zero extra
prefix tier memory. History explicitly sets the tier to 512 MiB. Archive
all report directories and avoid reusing an existing prefix for retries.
Run `python review/native/summarize.py PREFIX 3` after all timing runs.
Use `python review/native/behavior_report.py PREFIX MODE` for each other
mode. The reporters require complete input groups. A matching output
digest tests the observed response only.

[Standalone measurement results](RESULTS.md) include the three paired timing rounds and history checks.
