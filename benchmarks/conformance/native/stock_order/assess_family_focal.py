"""Assess the bounded GDN family intervention without relaxing exact logits."""
import json
from pathlib import Path
import sys

from assess_focal import compare, stages
from assess_integration import collect, controls, load_rows, peer

MODES = ("stock", "candidate0", "combined0", "combined1", "family", "family-repeat")


def evaluate(root, manifest):
    captures = root / "captures"
    raw = [load_rows(root / "evidence" / name) for name in
           ("raw-logits.jsonl", "head-input-rank-0.jsonl", "head-input-rank-1.jsonl")]
    traces, keys = {}, {}
    for mode in MODES:
        traces[mode] = {arm: collect(root, f"{arm}-{mode}-trace", raw) for arm in ("solo", "mixed")}
        keys[mode] = peer(root, f"mixed-{mode}-trace", raw)
    report = dict(
        logits={k: dict(solo_vs_mixed=controls(v["solo"], v["mixed"]),
                        mixed_vs_frozen_solo=controls(traces["stock"]["solo"], v["mixed"]))
                for k, v in traces.items()},
        timestamp_repeat=traces["family"] == traces["family-repeat"],
        key_repeat=keys["family"] == keys["family-repeat"],
        key_vs_hc={k: [original[0] for original, new in zip(keys["candidate0"], v, strict=True)
                       if original != new] for k, v in keys.items()},
        ranks={},
    )
    for rank in ("0", "1"):
        model = load_rows(captures / f"ie017-dispatch-rank{rank}.jsonl")
        gdn = load_rows(captures / f"ie017-gdn-rank{rank}.jsonl")
        record = {}
        for mode in MODES:
            labels = tuple(f"{arm}-{mode}-trace" for arm in ("solo", "mixed"))
            layers = compare(*(stages(model, label) for label in labels))
            first = next((x["stage"] for x in layers["matches"] if not x["exact"]), None)
            active = {}
            if mode in ("combined1", "family", "family-repeat"):
                for label in labels:
                    sites = {i: json.loads((captures / f"family-active-{i}-{label}-{rank}.json").read_text())
                             for i in manifest}
                    missing = [i for i, s in sites.items() if not s["exact"]]
                    active[label] = dict(sites=len(sites), mismatches=missing,
                                         projection_ms=sum(s["candidate_ms"] for s in sites.values()))
            record[mode] = dict(first_boundary=first, active=active,
                                observed_gdn=compare(*(stages(gdn, label) for label in labels)))
        report["ranks"][rank] = record
    return report


if __name__ == "__main__":
    run = Path(sys.argv[1])
    screen = json.loads((run / "screen.json").read_text())
    print(json.dumps(evaluate(run / "target", screen["manifest"]), indent=2))
