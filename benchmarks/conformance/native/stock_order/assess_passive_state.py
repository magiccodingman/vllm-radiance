"""Report exact focal boundaries only after forced-history and cache checks."""

import json
from pathlib import Path
import sys

from assess_expanded_window import compare_peer, data
from assess_integration import collect, controls, load_rows, peer


def state_rows(records, label):
    selected = {}
    for row in records:
        if row["label"] != label or not row["boundary"].startswith(("layer2-entry-", "layer4-attn-hc-", "layer5-entry-", "layer6-entry-", "layer22-entry-", "layer25-entry-")):
            continue
        key = row["position"], row["boundary"]
        if key in selected:
            raise ValueError("duplicate passive state at the requested boundary")
        selected[key] = row
    return selected


def compare_state(left, right):
    results = []
    for position, name in sorted(left.keys() | right.keys()):
        first = left.get((position, name))
        second = right.get((position, name))
        predecessor = None
        if name.endswith("-recurrent-entry"):
            predecessor = right.get((position, name.removesuffix("-entry") + "-predecessor-write"))
        offsets = [row["verifier_offset"] if row is not None else None for row in (first, second)]
        # Projection taps already index the focal row. The cache entry taps refer
        # to the start of its query partition, even at later verifier offsets.
        focal_row = not name.endswith(("-conv-storage", "-conv-window", "-recurrent-entry"))
        comparable = first is not None and second is not None and (focal_row or offsets == [0, 0])
        receipt = dict(position=position, boundary=name,
                            captured=[first is not None, second is not None],
                            verifier_offsets=offsets,
                            equal_bytes=first["sha256"] == second["sha256"] if comparable else None,
                            conv_storage_only=name.endswith("-conv-storage"))
        if predecessor is not None and first is not None and offsets[0] == 0 and offsets[1] is not None:
            if offsets[1] <= 0 or predecessor["verifier_offset"] != offsets[1]:
                raise ValueError("recurrent predecessor does not match focal verifier offset")
            receipt["materialized_predecessor_equal_bytes"] = first["sha256"] == predecessor["sha256"]
        results.append(receipt)
    return results



def compare_boundaries(records, labels):
    arms = []
    for label in labels:
        frames = {}
        for item in records:
            if item["label"] != label:
                continue
            key = item["position"], item["layer"], item["boundary"]
            if key in frames:
                raise ValueError("duplicate passive model boundary")
            frames[key] = item["sha256"]
        arms.append(frames)
    left, right = arms
    comparable = [key for key in left if key in right]
    return dict(compared=len(comparable),
                first_different=next((key for key in comparable if left[key] != right[key]), None))


def evaluate(root, frozen):
    old = data(frozen)
    raw = data(root)
    report = {}
    for arm in ("solo", "mixed"):
        labels = [f"{arm}-passive-{mode}-trace" for mode in ("target", "width3")]
        reference = collect(frozen, f"{arm}-gate-trace", old)
        target, verifier = [collect(root, label, raw) for label in labels]
        evidence = dict(verifier_vs_target=controls(target, verifier),
                        target_vs_frozen=controls(reference, target),
                        verifier_vs_frozen=controls(reference, verifier),
                        state_by_rank=[], model_boundaries_by_rank=[])
        if arm == "mixed":
            evidence["key"] = compare_peer(*(peer(root, label, raw) for label in labels))
        for rank in range(2):
            records = load_rows(root / "captures" / f"ie017-gdn-rank{rank}.jsonl")
            evidence["state_by_rank"].append(compare_state(*(state_rows(records, label) for label in labels)))
            boundaries = load_rows(root / "captures" / f"ie017-dispatch-rank{rank}.jsonl")
            evidence["model_boundaries_by_rank"].append(compare_boundaries(boundaries, labels))
        report[arm] = evidence
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(*map(Path, sys.argv[1:])), indent=2))
