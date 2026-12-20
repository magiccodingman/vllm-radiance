"""Summarize qualified cache paths and graph ownership without publishing token data."""
import argparse
import json
from pathlib import Path

from check_qwen4_hostkv_repeatability import analyze, compare_receipts
from run_qwen4_hostkv_repeatability import graph_scope_gate


def read_waves(root):
    return [json.loads(line) for line in (root / "cache-receipt.jsonl").read_text().splitlines()]


def quantify_comparisons(results):
    """Remove raw token and logprob data from the publishable report."""
    for row in results:
        for pair in row["comparisons"]:
            for witness in pair["witnesses"]:
                difference = witness.pop("first_token_difference")
                witness["first_differing_index"] = difference["position"] if difference else None
    return all(row["valid_controls"] and witness["exact"]
               for row in results for pair in row["comparisons"] for witness in pair["witnesses"])


def summarize(root, reference=None):
    waves = read_waves(root)
    result = analyze(waves)
    owners = [output["request_id"] for wave in waves for output in wave["outputs"]]
    if len(owners) != 16 or len(set(owners)) != len(owners):
        raise ValueError("expected 16 distinct device/host output requests")
    graph = graph_scope_gate(root / "captures", owners)
    metrics = [
        dict(repeat=wave["repeat"], arm=wave["arm"], host_load_bytes=wave["load_bytes"],
             external_hits=wave["external_hits"], preemptions=wave["preemptions"],
             peak_active=wave["peak_request_count"],
             cached_tokens=[output["cached"] for output in wave["outputs"]])
        for wave in waves
    ]
    exact = quantify_comparisons(result)
    report = dict(graph=graph, cache=metrics, comparisons=result,
                  passed=graph["passed"] and exact)
    if reference is not None:
        matched = compare_receipts(read_waves(reference), waves)
        report["reference_exact"] = quantify_comparisons(matched)
        report["reference_comparisons"] = matched
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run, args.reference), indent=2))
