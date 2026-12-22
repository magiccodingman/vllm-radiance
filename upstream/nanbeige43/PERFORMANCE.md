# IQ8R tuning on one R9700

Base revision `48ff390568a33687b62fb69b099e1a898be2ba50`. Use the [pinned IQ8R bundle and plugins](README.md) without adapters. This campaign changes no production defaults.

1. Compare target only and the existing seven-to-three DFlash2 policy. Screen higher prefill budgets and C64 admission using matched cold prompts. Separate sustained per-stream decode, prompt latency and aggregate output over wall time.
2. Identify where verification loses throughput. Test a load or acceptance cutoff only if the observed crossover justifies it. Account for the difference between submitted clients and decoding sequences.
3. Inspect the GQA cache writer and both attention readers before implementing a native FP8 KV path. Preserve INT8 controls. Require real E4M3 storage and consumption, kernel evidence and numerical checks before reporting FP8 results.
4. Use profiling to choose a bounded IQ8R kernel experiment. Retain negative results. Repeat promising settings under matched workloads and report numerical limitations alongside performance.

Keep diagnostic runs separate from steady-state timings. Reuse the prior token checks. Exact greedy parity across shapes remains open in the baseline. Never infer parity from speed or acceptance.
