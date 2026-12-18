"""Matched stock verifier mode and repeatability control on the experimental endpoint."""

import argparse
import json
from pathlib import Path

from check_qwen4_packaged_natural import TASKS, completion, digest
from check_qwen4_packaged_stock_mtp import counters


def run(mode):
    rows = []
    for index, (task, (prompt, _)) in enumerate(TASKS.items()):
        for offset, temperature in enumerate((0, 0.6)):
            results = []
            for repeat in range(2):
                before = counters()
                observed = completion(prompt, mode, 4 * index + 2 * offset + repeat, temperature)
                delta = {key: count - before[key] for key, count in counters().items()}
                if mode == "target-only":
                    if any(delta.values()):
                        raise ValueError("Target-only backend generated drafts")
                elif not 0 < delta["drafts"] <= delta["drafted"] or not 0 <= delta["accepted"] <= delta["drafted"]:
                    raise ValueError(f"{mode} did not produce consistent draft evidence")
                results.append(dict(
                    tokens=digest(observed["ids"]), text=digest(observed["text"]),
                    scores=digest(observed["scores"]), prompt_tokens=observed["prompt_tokens"],
                    wall_ms=observed["wall_ms"], counters=delta,
                ))
            rows.append(dict(task=task, prompt_sha256=digest(prompt), temperature=temperature, repeats=results,
                             repeat_exact={key: results[0][key] == results[1][key]
                                           for key in ("tokens", "text", "scores", "prompt_tokens")}))
    return dict(mode=mode, seed=125, concurrency=1, output_tokens=32, cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("target-only", "mtp", "dflash"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run(args.mode)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
