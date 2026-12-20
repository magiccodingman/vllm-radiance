"""Validate observer fidelity before identifying the first unequal graph layer."""
import argparse
import json
from pathlib import Path

from assess_cache_native_window_matrix import assess
from assess_graph_norm_dispatch import read_rows
from graph_layer_receipt import GDN_STAGES
from qwen_r9700_lab.diagnostic_contract import require_sha
from qwen_r9700_lab.natural_telemetry import exact_native_id


def compare(root, control, position, *, require_gdn=False, require_state=False, candidate=False):
    stock = assess(control, position, include_fingerprints=True)
    observed = assess(root, position, include_fingerprints=True)
    if stock != observed and not candidate:
        raise ValueError("graph layer observer changed scoped focal fingerprints or geometry")
    if [(arm["label"], arm["rows"]) for arm in stock["arms"]] != [
        (arm["label"], arm["rows"]) for arm in observed["arms"]
    ]:
        raise ValueError("candidate changed required FULL graph geometry")
    cases = read_rows(root / "held-width3.json")
    results = []
    for rank in range(2):
        rows = read_rows(root / "captures" / f"ie024-graph-layer-rank{rank}.jsonl")
        panels = {}
        gdn_panels = {}
        spans = {}
        entries = {}
        for case, arm in zip(cases, observed["arms"], strict=True):
            receipt, = [row for row in case["outputs"] if row["case"] == "timestamp"]
            physical_row, = [row for name, row, pos in arm["rows"]
                             if name == "timestamp" and pos == position]
            capture, = [row for row in rows if exact_native_id(row["owner"], "ie004-" + receipt["owner"])]
            if (capture["position"], capture["row"]) != (position, physical_row):
                raise ValueError("observed decoder boundary has incorrect physical row custody")
            panels[case["label"]] = capture["records"]
            gdn_panels[case["label"]] = capture.get("gdn", {})
            spans[case["label"]] = capture.get("gdn_span", {})
            entries[case["label"]] = capture.get("gdn_entry")
            if require_state:
                if set(spans[case["label"]]) != set(gdn_panels[case["label"]]):
                    raise ValueError("GDN span does not match captured focal stages")
                for stage, fingerprints in spans[case["label"]].items():
                    if len(fingerprints) != 4 or fingerprints[1] != gdn_panels[case["label"]][stage]:
                        raise ValueError("GDN span lacks the expected offset-one custody")
                    for fingerprint in fingerprints:
                        require_sha(fingerprint)
                entry = entries[case["label"]]
                if not entry or not 1 <= entry["accepted"] <= 4 or entry["slot"] <= 0:
                    raise ValueError("missing or invalid GDN entry state receipt")
                require_sha(entry["sha256"])
        gdn_baseline = gdn_panels.pop("baseline")
        if require_gdn and "attention-input" not in gdn_baseline:
            raise ValueError("missing layer-eight graph attention input")
        for values in (gdn_baseline, *gdn_panels.values()):
            if set(values) != set(gdn_baseline) or set(values) - set(GDN_STAGES):
                raise ValueError("GDN stage inventories do not match")
            for value in values.values():
                require_sha(value)
        baseline = panels.pop("baseline")
        keys = [(layer, stage) for layer, stage, _ in baseline]
        expected = [(layer, stage) for layer in range(len(keys) // 2)
                    for stage in ("attention-output", "mlp-output")]
        if not keys or keys != expected:
            raise ValueError("incomplete decoder boundary inventory")
        for arm, records in panels.items():
            if [(layer, stage) for layer, stage, _ in records] != keys:
                raise ValueError("decoder boundary inventories do not match")
            differences = [key for key, left, right in zip(keys, baseline, records, strict=True)
                           if left[2] != right[2]]
            result = dict(rank=rank, arm=arm, comparisons=len(keys),
                                first_difference=differences[0] if differences else None,
                                differences=differences,
                                layer_eight_gdn={stage: gdn_baseline[stage] == gdn_panels[arm][stage]
                                                 if stage in gdn_baseline else None
                                                 for stage in GDN_STAGES})
            if require_state:
                result["gdn_span_exact_by_offset"] = {
                    stage: [left == right for left, right in zip(values, spans[arm][stage], strict=True)]
                    for stage, values in spans["baseline"].items()
                }
                reference, observed_entry = entries["baseline"], entries[arm]
                result["gdn_entry"] = dict(
                    exact=reference["sha256"] == observed_entry["sha256"],
                    accepted_prior_tokens=[reference["accepted"], observed_entry["accepted"]],
                    same_physical_slot=reference["slot"] == observed_entry["slot"],
                )
            results.append(result)
    report = dict(position=position, observer_exact=stock == observed, ranks=results)
    if candidate:
        reference = stock["arms"][0]["timestamp_fingerprints"]
        report["candidate_logits_exact_to_stock_baseline"] = {
            arm["label"]: [a == b for a, b in zip(arm["timestamp_fingerprints"], reference, strict=True)]
            for arm in observed["arms"]
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--position", type=int, required=True)
    parser.add_argument("--require-gdn", action="store_true")
    parser.add_argument("--require-state", action="store_true")
    args = parser.parse_args()
    print(json.dumps(compare(args.run, args.control, args.position, require_gdn=args.require_gdn or args.require_state, require_state=args.require_state), indent=2))
