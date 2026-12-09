"""Verify exact observer fidelity before inspecting the next MoE boundary."""
import json
from pathlib import Path
import sys

from assess_integration import collect, load_rows, peer

ARMS = ("solo-family-trace", "mixed-family-trace")


def read(root):
    names = ("raw-logits.jsonl", "head-input-rank-0.jsonl", "head-input-rank-1.jsonl")
    raw = [load_rows(root / "evidence" / name) for name in names]
    return {"timestamp": [collect(root, arm, raw) for arm in ARMS],
            "key": peer(root, ARMS[1], raw)}


def assess(run, before):
    root = run / "target"
    if read(root) != read(before / "target"):
        raise ValueError("MoE observer changed frozen family result")
    ranks = {}
    for rank in range(2):
        model = load_rows(root / "captures" / f"ie017-dispatch-rank{rank}.jsonl")
        gdn = load_rows(root / "captures" / f"ie017-gdn-rank{rank}.jsonl")
        observed = [x for x in model if x.get("layer") == 7 and x["boundary"] == "mlp-input"]
        observed += [x for x in gdn if x["boundary"].startswith("moe-followon-")]
        arms = []
        for arm in ARMS:
            trace = [row for row in observed if row["label"] == arm]
            keyed = {row["boundary"]: row["sha256"] for row in trace}
            if len(trace) != len(keyed):
                raise ValueError("ambiguous duplicate MoE stage")
            arms.append(keyed)
        solo, mixed = arms
        shared = solo.keys() & mixed.keys()
        if "mlp-input" not in shared or "moe-followon-fused-experts-output" not in shared:
            raise ValueError("missing input or final MoE boundary")
        # The shared and routed branches may execute in different orders.
        ranks[rank] = dict(exact={key: solo[key] == mixed[key] for key in sorted(shared)},
                           solo_order=list(solo), mixed_order=list(mixed))
    return dict(observer_fidelity=True, ranks=ranks)


if __name__ == "__main__":
    print(json.dumps(assess(*map(Path, sys.argv[1:])), indent=2))
