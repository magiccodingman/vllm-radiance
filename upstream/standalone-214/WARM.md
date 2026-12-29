# Returning agents on Muse Glimmer

A tool turn usually appends a small tail to a long prefix. Measure how quickly
a worker gets back to work, including queueing, checkpoint restore, prefill
and generation. Keep this separate from BetterBench C1 and saturated decode.

## Private replay

Use the [numerical TP2 kit](CONCURRENCY.md), refreshed IQ4R DFlash2 Vision
file, exact TP wire, INT8 KV, adaptive width 15, tip-only retention, 40
snapshot slots, exact resume, no vision patches and a fresh private server
per arm. Bind to authenticated loopback on port 19883. Export RAD_TRIAL_KEY
and RAD_TOKENIZER_ROOT in the benchmark environment as in long_agents.py.
Keep GPU order, model, template, CPU allocation, context limit and test
histories fixed across comparisons. Stop on server errors or preemptions
that prevent the requested concurrency and label those runs explicitly.

Run from this directory with httpx and tokenizers. Use separate empty
directories. The control files must remain available to every candidate.

```sh
mkdir control candidate
python3 warm_agents.py control 32 8 3
# Restart on the same devices with the candidate settings.
python3 warm_agents.py candidate 32 8 3 control
python3 warm_scores.py 32 3 control candidate
```

The arguments are output directory, sessions, nominal history in Ki tokens,
warm waves and optional control directory. A zero size selects a mixed
ladder of 12 x 8K, 8 x 32K, 6 x 64K, 4 x 128K and 2 x 252K for 32 sessions.
Use one or two warm waves on this ladder and check the largest requested
length against the server limit. Set WARM_STAGGER=0.18 on both arms for
180 ms between submissions in each return wave. Use fewer active server
slots than client sessions to exercise waiting and host restoration.

Each synthetic history starts with a distinct project number. Initial lengths
vary by up to 3,135 tokens for nonzero sizes. Generate 32 greedy IDs cold,
append the control reply and a synthetic tool update of 220-1,945 tokens,
then force 156 output IDs per return. The next wave uses the control reply
even after a mismatch. These are synchronized waves with optional offsets,
not a trace of live agents or a measure of task quality. The sizes are
informed by aggregate usage statistics. No original conversations are needed.

Use wall time summed over return waves. Include request serialization and
stream completion, exclude cold setup and between-wave fixture construction.
First-token times start at submission. For simultaneous requests all clients
share the release clock. Report pooled median and nearest-rank p95. The gap
metric is p95 across each request's longest interval between streamed token
arrivals. A full miss has zero cached prompt tokens. Prompt minus cached
includes both new tokens and recomputation. A hit can still redo work.
Use independent raw ID comparison. The control's own match field is
tautological. Any changed prompt invalidates the comparison.

For score checks run resume_gate.py on a fresh server per arm, redirect
stdout to a private capture, then run it with two capture paths. It compares
all top-five traces and emitted IDs at the short-row transition across solo,
mixed and reordered calls. Keep the existing release gates as well.
