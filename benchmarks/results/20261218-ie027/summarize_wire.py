"""Summarize IE-027 paired runs without exporting prompts, responses or logs."""
import argparse
from itertools import product
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261208-ie-026"))
from assess_grouped_wire import assess_grouped, comparisons


def summarize(pairs):
    return {
        "pairs": len(pairs),
        "tokens_text_finish": sum(all(x[k] for k in ("exact_tokens", "exact_text", "exact_finish")) for x in pairs),
        "top": sum(x["exact_top"] for x in pairs),
        "selected": sum(x["changed_selected"] == 0 for x in pairs),
        "max_selected_delta": max(x["max_abs"] for x in pairs),
    }


def wave(path, concurrency):
    result = json.loads(path.read_text())
    if (result["submitted"], result["completed"], result["input_tokens"],
            result["output_tokens"]) != (concurrency, concurrency, 2048, 128):
        raise ValueError("unexpected serving geometry or incomplete wave")
    return {key: result[key] for key in (
        "peak_active", "peak_queued", "aggregate_output_tps", "median_request_decode_tps",
        "median_ttft_s", "server_metric_error", "server_metric_deltas", "sampling_errors")}


def report(root, arms=("stock", "ordered"), trials=("measured",)):
    result = {}
    for arm in arms:
        folder = root / arm
        evidence = assess_grouped(folder / "solo", folder / "grouped")
        result[arm] = {k: summarize(v) for k, v in evidence.items() if k != "wire_sha256"}
        result[arm]["wire_sha256"] = evidence["wire_sha256"]
        for c in (1, 2):
            for trial in trials:
                suffix = "" if trial == "measured" else f"_{trial}"
                result[arm][f"C{c}{suffix}"] = wave(folder / f"{c}-{trial}.json", c)
    return result


def cross(left, right):
    results = {}
    for mode, role in (("solo", "focal"), ("grouped", "focal"), ("grouped", "peer")):
        a, b = [[json.loads((folder / mode / f"{n}.json").read_text())[role]
                 for n in range(3)] for folder in (left, right)]
        results[f"{mode}_{role}"] = summarize(comparisons(product(a, b)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dflash", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--decode", type=Path,
                        help="Fused and reference decode crossover directory")
    args = parser.parse_args()
    data = {"dflash": report(args.dflash)}
    if args.target:
        data["target"] = report(args.target)
        for arm in ("stock", "ordered"):
            data[f"target_vs_dflash_{arm}"] = cross(args.target / arm, args.dflash / arm)
    if args.decode:
        data["decode"] = report(args.decode, ("fused", "reference"),
                                ("measured", "second", "third"))
        data["fused_vs_reference"] = cross(args.decode / "fused", args.decode / "reference")
        for arm in ("fused", "reference"):
            data[f"{arm}_vs_ordered"] = cross(args.decode / arm, args.dflash / "ordered")
    print(json.dumps(data, indent=2, allow_nan=False))
