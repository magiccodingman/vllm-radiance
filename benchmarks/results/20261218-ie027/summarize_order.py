"""Check each natural prompt alone and in each paired API submission order."""
import json
import sys
from itertools import combinations, product
from pathlib import Path

from summarize_natural import check, panel


def assess(root):
    result = {"run": root.resolve().name}
    for role, baseline in (("peer", "peeronly"), ("focal", "solo")):
        solo = panel(root / "parameter", baseline, role)
        data = {"solo": check(combinations(solo, 2))}
        for mode in ("grouped", "first", "second"):
            other = panel(root / "parameter", mode, role)
            data[mode] = check(combinations(other, 2))
            data["solo_vs_" + mode] = check(product(solo, other))
        result[role] = data
    return result


def summarize(root):
    result = assess(root)
    waves = []
    for trial in ("measured", "second", "third"):
        wave = json.loads((root / "parameter" / f"c2-{trial}.json").read_text())
        if (wave["submitted"], wave["completed"], wave["input_tokens"], wave["output_tokens"]) != (2, 2, 2048, 128):
            raise ValueError("incomplete wave or unexpected geometry")
        if wave["sampling_errors"] or wave["server_metric_error"]:
            raise ValueError("incomplete telemetry")
        waves.append({k: wave[k] for k in ("aggregate_output_tps", "median_request_decode_tps",
                                          "median_ttft_s", "peak_active", "peak_queued")})
    result["waves"] = waves
    return result


if __name__ == "__main__":
    left, right = map(Path, sys.argv[1:])
    report = {"fp8": summarize(left), "bf16": summarize(right)}
    report["peer_cross"] = {mode: check(product(panel(left / "parameter", mode, "peer"),
                                                panel(right / "parameter", mode, "peer")))
                            for mode in ("peeronly", "grouped", "first", "second")}
    print(json.dumps(report, indent=2, allow_nan=False))
