"""Report exact target-only controls for both owners before wider qualification."""
import json
from pathlib import Path
import sys

repo = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(repo / "benchmarks/results/20261207-rad-dot-tstamp-003"))
from assess_timestamp import collect, controls, load_rows
from qwen_r9700_lab.diagnostic_contract import authenticate, private_json
from qwen_r9700_lab.forced_history import ForcedHistory
from qwen_r9700_lab.natural_telemetry import exact_native_id
from qwen_r9700_lab.qwen4_forced_worker import native_logit_observations


def exactly(a, b):
    return a["wire"] == b["wire"] and all(
        r["logit_exact"] and all(r["head_exact"]) for r in controls(a, b))


def peer(root, label, streams):
    request = json.loads((root / f"{label}.json").read_text())[0]
    signed = private_json(root / "history" / (request["key"] + ".json"))
    authenticate(signed)
    history = ForcedHistory(tuple(signed["prefix"]), tuple(signed["suffix"]))
    owner = "ie004-" + request["key"]
    if request["history_sha256"] != history.sha256 or request["cached"] != 10880 or not request["exact"]:
        raise ValueError("Key failed its frozen token/cache control")
    values = [native_logit_observations([r for r in stream if exact_native_id(r["request"], owner)], history, 6)
              for stream in streams]
    return [(r.position, r.value_sha256, a.value_sha256, b.value_sha256)
            for r, a, b in zip(*values, strict=True)]


def main(run, prior):
    root = run / "target"
    raw = [load_rows(root / "evidence" / name) for name in
           ("raw-logits.jsonl", "head-input-rank-0.jsonl", "head-input-rank-1.jsonl")]
    labels = ("mixed-0", "mixed-1", "solo-0", "solo-1", "solo-stock-trace", "mixed-stock-trace",
              "solo-candidate-0", "solo-candidate-1", "mixed-candidate-0", "mixed-candidate-1",
              "solo-candidate-trace", "mixed-candidate-trace")
    records = {k: collect(root, k, raw) for k in labels}
    control = json.loads(prior.read_text())["traces"]
    stock = {k: records[k] == control["target-" + k.split("-")[0]][int(k.endswith("-1"))]
             for k in labels[:6]}
    repeats = {}
    for mode in ("solo", "mixed"):
        a = records[f"{mode}-candidate-0"]
        repeats[mode] = all(records[f"{mode}-candidate-{b}"] == a for b in ("1", "trace"))
    keys = {k: peer(root, k, raw) for k in labels if k.startswith("mixed-")}
    k_ref = keys["mixed-0"]
    key_misses = {k: [a[0] for a, b in zip(k_ref, v, strict=True) if a != b] for k, v in keys.items()}
    a, b = records["solo-candidate-0"], records["mixed-candidate-0"]
    active = controls(a, b)
    against_stock = controls(records["solo-0"], b)
    result = {"stock_fidelity": stock, "candidate_repeatability_and_observer_fidelity": repeats,
              "key_vs_frozen_stock_misses": key_misses,
              "timestamp_mixed_vs_candidate_solo": active,
              "timestamp_mixed_vs_frozen_solo": against_stock,
              "timestamp_gate": exactly(a, b) and exactly(records["solo-0"], b),
              "strict_gate": False, "ranks": {}}
    for rank in range(2):
        raw_trace = load_rows(root / "captures" / f"ie017-dispatch-rank{rank}.jsonl")
        traces = [[(r["layer"], r["boundary"], r["sha256"], r["dispatch"])
                   for r in raw_trace if r["label"] == label and r["position"] == 12298]
                  for label in ("solo-candidate-trace", "mixed-candidate-trace")]
        if [r[:2] for r in traces[0]] != [r[:2] for r in traces[1]] or not traces[0]:
            raise ValueError("unmatched candidate frontier")
        first = next((r[:2] for r, q in zip(*traces, strict=True) if r[2] != q[2]), None)
        result["ranks"][str(rank)] = {"first_candidate_solo_mixed_difference": first,
                 "mixed_focal_dispatch": traces[1][-1][3],
                 "compared_boundaries": len(traces[0])}
    result["strict_gate"] = (all(stock.values()) and all(repeats.values())
                              and not any(key_misses.values()) and result["timestamp_gate"])
    return result


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2))
