# Synthetic task smoke benchmark

Use Python 3.11+ and httpx (tested with 0.28.1). On the isolated server with RAD_TRIAL_KEY already set, run

    python3 bench.py results.jsonl --concurrency 1 8 16 32 --tasks 32 > summary.jsonl

Omit --tasks for just one wave per concurrency. A partial suite can use --kind agent or --kind code. Never append or overwrite the output. Keep raw choices private. Use separate files per configuration. Same prompts and task order across configurations allow matched comparisons. With one wave per concurrency only the common task indices match. No warmup or cache reset is implicit.

Each wave starts C tasks together and waits for all to finish. Task latency spans both HTTP turns and local lookup for agents, or one HTTP turn for code. Quantiles use nearest rank over all tasks including failures. TPS uses API completion tokens including reasoning over summed wave wall times. Errors, length stops and missing completions count against success. Compare success counts alongside timing. Agent success requires exactly one matching function call and an exact final bin code after whitespace trimming. Code pending_tests means a nonempty natural stop only.

Copy the raw JSONL to the workstation for offline checking. Use the locally pinned .NET 10 SDK Docker image and no GPU.

    python3 check.py results.jsonl > judgments.jsonl

Only pass counts as coding success. Each unique method compiles and runs once per checker invocation in a disposable, non-root, network-disabled container with no host mounts. The checker accepts one optional surrounding C# fence and includes System and System.Linq. It compares stdout against an independent Python oracle for 40 cases including integer extremes, empty input and duplicates, and checks for mutation. Exit 21 indicates compiler failure, 22 runtime failure or mutation, 124 timeout. Other container errors warrant inspection before interpreting scores. These four closely related counting exercises and a single lookup scenario do not measure general coding or agent capability.
