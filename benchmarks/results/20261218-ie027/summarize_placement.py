"""Summarize all measured placement waves, retaining within-phase variability."""
import json
import sys
from pathlib import Path
from statistics import median

from summarize_wire import sampled_gpu, wave


def counter(path, key):
    values = [int(value) for name, value in
              (line.split() for line in path.read_text().splitlines()) if name == key]
    if len(values) != 1:
        raise ValueError(f"{path} missing unique {key}")
    return values[0]


def read_bytes(path):
    return sum(int(item.split("=")[1]) for item in path.read_text().split()
               if item.startswith("rbytes="))


def summarize(folder, phase, c):
    rows = []
    for trial in ("measured", "second", "third"):
        name = f"{phase}-{c}-{trial}"
        data = wave(folder / f"{name}.json", c)
        if data["server_metric_error"] or data["sampling_errors"]:
            raise ValueError(f"{name} has missing telemetry")
        metrics = data.pop("server_metric_deltas")
        for key in ("spec_decode_num_draft_tokens_total",
                    "spec_decode_num_accepted_tokens_total", "num_preemptions_total"):
            matches = [v for k, v in metrics.items() if k.split("{")[0] == key]
            if len(matches) != 1:
                raise ValueError(f"{name} missing unique {key}")
            data[key] = matches[0]
        for key in ("usage_usec", "nr_periods", "nr_throttled", "throttled_usec"):
            before, after = [counter(folder / f"{name}-{edge}.cpu", key)
                             for edge in ("before", "after")]
            data[key] = after - before
        data["read_bytes"] = (read_bytes(folder / f"{name}-after.io") -
                              read_bytes(folder / f"{name}-before.io"))
        data["gpu"] = sampled_gpu(folder, name)
        rows.append(data)
    keys = ("median_request_decode_tps", "aggregate_output_tps", "median_ttft_s",
            "nr_throttled", "throttled_usec", "read_bytes")
    return {"median": {key: median(row[key] for row in rows) for key in keys},
            "trials": rows}


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    print(json.dumps({"run": root.name, "phases": {
        phase: {f"C{c}": summarize(root / "parameter", phase, c) for c in (1, 2)}
        for phase in ("wide", "narrow", "narrow2", "wide2")
    }}, indent=2, allow_nan=False))
