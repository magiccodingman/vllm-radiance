"""Bind selected ROCm dispatch records to frozen block-7 request and operand receipts."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys

from assess_graph_norm_dispatch import read_rows
from assess_prefill_state_receipt import assess
from qwen_r9700_lab.diagnostic_contract import require_sha
from qwen_r9700_lab.natural_telemetry import exact_native_id

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "results" / "20261207-rad-dot-hctrace-014"))
from assess_roctx import correlate


def report(root, control):
    fidelity = assess(root, control, 12305, require_operands=True, require_activations=True,
                      boundary_position=10974, require_qsa=True, require_selector=True, require_raw=True)
    capture = root / "captures"
    receipts = read_rows(root / "held-width3.json")
    results = []
    weights = set()
    for rank in range(2):
        scopes = read_rows(capture / f"ie024-selector-roctx-rank{rank}.jsonl")
        raw = read_rows(capture / f"ie024-selector-raw-rank{rank}.jsonl")
        pid, = {row["pid"] for row in scopes}
        path = capture / "profiler" / f"{pid}_results.json"
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        profile, = json.loads(path.read_text())["rocprofiler-sdk-tool"]
        if profile["metadata"]["pid"] != pid or len(scopes) != len(receipts):
            raise ValueError("profile does not belong to the expected worker and arm inventory")
        for arm in receipts:
            witness, = [row for row in arm["outputs"] if row["case"] == "timestamp"]
            owner = "ie004-" + witness["owner"]
            scope, = [row for row in scopes if exact_native_id(row["owner"], owner)]
            activation, = [row for row in raw if row["stage"] == "input"
                           and exact_native_id(row["owner"], owner)]
            grade, = [row for row in fidelity["arms"] if row["rank"] == rank and row["label"] == arm["label"]]
            if (scope["rank"] != rank or scope["position"] != activation["position"]
                    or scope["activation"] != activation["sha256"]
                    or scope["shape"] != [sum(grade["scheduler_rows"]), 2048]):
                raise ValueError("ROCm projection scope does not match the replay operands")
            weights.add(require_sha(scope["weight"]))
            results.append(dict(rank=rank, label=arm["label"], shape=scope["shape"],
                                trace_sha256=digest, dispatch=correlate(profile, scope["marker"])))
    if len(weights) != 1:
        raise ValueError("replicated stock QSA weights differed between trace arms")
    return dict(observer_exact=fidelity["observer_exact"], weight_sha256=next(iter(weights)), arms=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("control", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.run, args.control), indent=2))
