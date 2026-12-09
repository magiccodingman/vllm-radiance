"""Compare warm stock streaming across eager and one-row FULL decode."""
import argparse
import json
from pathlib import Path
import statistics

from assess_qwen4_full_graph_telemetry import assess as full_telemetry
from check_qwen4_packaged_natural import TASKS, stream


PROMPT = TASKS["csharp-first-duplicate"][0]
MODES = ("eager", "full")
WARMUPS = 2
REPETITIONS = 4
METRICS = ("ttft_ms", "output_tps", "wall_ms")


def run(root, mode, phase):
    warmup = phase == "warmup"
    iterations = range(WARMUPS) if warmup else range(WARMUPS, WARMUPS + REPETITIONS)
    rows = [dict(warmup=warmup, **stream(PROMPT, "unmarked", 900 + i)) for i in iterations]
    with (root / f"{mode}-{phase}.json").open("x") as output:
        json.dump(rows, output, indent=2, allow_nan=False)


def assess(root):
    telemetry = full_telemetry((root / "full-replay-window.log").read_text())
    results = {}
    for mode in MODES:
        rows = (json.loads((root / f"{mode}-warmup.json").read_text())
                + json.loads((root / f"{mode}-measure.json").read_text()))
        if [row["warmup"] for row in rows] != [True] * WARMUPS + [False] * REPETITIONS:
            raise ValueError("Unmatched warmup or measurement count")
        measurements = rows[WARMUPS:]
        results[mode] = {
            "requests": measurements,
            "median": {metric: statistics.median(row[metric] for row in measurements)
                       for metric in METRICS},
        }
    expected = {"FULL": (1, 47 * REPETITIONS), "NONE": (58, REPETITIONS)}
    observed = {row["mode"]: (row["unpadded"], row["iterations"]) for row in telemetry}
    if len(telemetry) != 2 or observed != expected:
        raise ValueError("Graph replay and prefill telemetry do not cover the measured request window")
    return dict(run=root.name, image=(root / "target/image-id.txt").read_text().strip(),
                input_tokens=58, output_tokens=48, results=results, runtime=telemetry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=(*MODES, "assess"))
    parser.add_argument("--phase", choices=("warmup", "measure"), default="measure")
    args = parser.parse_args()
    if args.mode == "assess":
        print(json.dumps(assess(args.root), indent=2, allow_nan=False))
    else:
        run(args.root, args.mode, args.phase)
