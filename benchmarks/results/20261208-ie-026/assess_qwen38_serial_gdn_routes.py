"""Compare a serial GDN candidate against stock and the all-R4D serial arm."""

import argparse
import hashlib
from pathlib import Path
import json
import re

from assess_qwen38_natural_oracle import compare, load_arm, read


def load(root):
    if (root / "exit-status.txt").read_text().strip() != "0" or (root / "watchdog-stop").exists():
        raise ValueError(f"guarded run failed: {root.name}")
    restored = read(root / "restored-stream.json")
    if not restored["done"] or restored["finish_events"] != 1 or restored["content_chunks"] < 1:
        raise ValueError(f"endpoint restoration failed: {root.name}")
    metrics, traces = load_arm(root, "control", speculative=False)
    return metrics, traces, restored


def classify_beta_ablation(receipt):
    ranks = receipt["ranks"]
    if [row["rank"] for row in ranks] != [0, 1]:
        raise ValueError("beta ablation requires both rank receipts")
    if not all(row["result"]["unrounded_packed_candidate"] for row in ranks):
        raise ValueError("wrong packed recurrence variant")
    for row in ranks:
        controls = row["result"]["r4d"]
        if set(controls) != {"1", "4"} or not all(
            case["verifier_output_exact"] and case["verifier_state_exact"]
            for case in controls.values()
        ):
            raise ValueError("R4D replay failed to reproduce the live output and state")
    output = all(row["result"]["serial_replay"]["verifier_output_exact"] for row in ranks)
    state = all(row["result"]["serial_replay"]["verifier_state_exact"] for row in ranks)
    return {"output_exact": output, "next_state_exact": state, "exact": output and state}



def grade(candidate, stock, r4d):
    metrics, traces, restoration = load(candidate)
    log = (candidate / "control.log").read_text()
    ranks = sorted({int(rank) for rank in re.findall(
        r"Worker_TP(\d+).*serial-stock-conv-r4d-recurrence path live", log
    )})
    if ranks != [0, 1]:
        raise ValueError("combined stock-convolution and R4D recurrence dispatch not proven on both ranks")
    comparisons = {}
    for label, root in (("stock_target", stock), ("all_r4d_serial", r4d)):
        _, expected, _ = load(root)
        if traces.keys() != expected.keys():
            raise ValueError(f"{label}: mismatched fixture inventory")
        comparisons[label] = {key: compare(expected[key], trace) for key, trace in traces.items()}
    return {"run": candidate.name, "references": [stock.name, r4d.name],
            "gdn_source_sha256": hashlib.sha256(
                (candidate / "target" / "radiance_gdn.py").read_bytes()
            ).hexdigest(),
            "dispatch_ranks": ranks, "metrics": metrics, "comparisons": comparisons,
            "restoration": restoration}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "stock", "r4d"):
        parser.add_argument(name, type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
