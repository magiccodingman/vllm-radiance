"""Verify candidate dispatch and natural-output parity on the cached QSA panel."""

import argparse
import json
from pathlib import Path

from assess_graph_norm_dispatch import read_rows
from qwen_r9700_lab.diagnostic_contract import require_sha
from qwen_r9700_lab.natural_telemetry import exact_native_id


def assess(root, *, candidate=True):
    panels = read_rows(root / "held-width3.json")
    if [p["label"] for p in panels] != ["baseline", "swap", "later-peer"]:
        raise ValueError("unexpected natural QSA panel")
    captures = [read_rows(root / "captures" / f"ie024-selector-prefill-rank{rank}.jsonl")
                for rank in (0, 1)]
    baseline = None
    results = []
    for panel, rows in zip(panels, (2846, 2846, 2853), strict=True):
        by_name = {item["case"]: item for item in panel["outputs"]}
        if len(panel["outputs"]) != 2 or set(by_name) != {"timestamp", "key"}:
            raise ValueError("did not capture the prescribed request pair")
        focal = by_name["timestamp"]
        for item in by_name.values():
            if item["cached"] != 10880 or not 1 <= item["committed"] <= 8:
                raise ValueError("unexpected cache or decode receipt")
            for field in ("prompt_sha256", "token_sha256", "text_sha256"):
                require_sha(item[field])
        selectors = []
        for events in captures:
            item, = [e for e in events if exact_native_id(e["owner"], focal["owner"])]
            if item["q_only_candidate"] is not candidate or item["position"] != 10974 or item["shapes"]["rows"] != rows:
                raise ValueError("unexpected candidate dispatch descriptor")
            if set(item["fingerprints"]) != {"query", "key-bytes", "scores", "blocks", "selected"}:
                raise ValueError("incomplete selector fingerprints")
            for fingerprint in item["fingerprints"].values():
                require_sha(fingerprint)
            selectors.append(item["fingerprints"])
        if baseline is None:
            baseline = focal, selectors
        if focal["prompt_sha256"] != baseline[0]["prompt_sha256"]:
            raise ValueError("focal prompt changed between peer arrangements")
        results.append(dict(
            arm=panel["label"], rows=rows, cached=focal["cached"], committed=focal["committed"],
            wire_exact=all(focal[key] == baseline[0][key] for key in ("token_sha256", "text_sha256", "finish")),
            selector_changed_by_rank=[
                [key for key in observed if observed[key] != expected[key]]
                for observed, expected in zip(selectors, baseline[1], strict=True)
            ],
        ))
    return results


def compare(candidate_root, control_root):
    report = dict(candidate=assess(candidate_root), stock=assess(control_root, candidate=False))
    candidate = read_rows(candidate_root / "held-width3.json")
    stock = read_rows(control_root / "held-width3.json")
    comparison = []
    for a, b in zip(candidate, stock, strict=True):
        if a["label"] != b["label"]:
            raise ValueError("candidate and control arms differ")
        cases = {}
        for x, y in zip(a["outputs"], b["outputs"], strict=True):
            if any(x[k] != y[k] for k in ("case", "prompt_sha256", "cached")):
                raise ValueError("candidate and control prompts or cached spans differ")
            cases[x["case"]] = {
                "token_exact": x["token_sha256"] == y["token_sha256"],
                "text_exact": x["text_sha256"] == y["text_sha256"],
                "finish_exact": x["finish"] == y["finish"],
                "committed_exact": x["committed"] == y["committed"],
            }
        comparison.append(dict(arm=a["label"], cases=cases))
    return dict(**report, candidate_vs_stock=comparison)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stock", action="store_true")
    parser.add_argument("--compare-stock", type=Path)
    args = parser.parse_args()
    result = (compare(args.root, args.compare_stock) if args.compare_stock
              else assess(args.root, candidate=not args.stock))
    print(json.dumps(result, indent=2))
