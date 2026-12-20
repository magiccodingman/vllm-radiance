"""Build a fail-closed manifest from the checkpoint and physical screen."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

from assess_followon_gdn import frozen

LABELS = ("solo-combined0-trace", "mixed-combined0-trace")


def qualify(arms, weight, kernel):
    solo, mixed = arms
    if any(x.get("excluded") for x in arms):
        return "unsupported runtime descriptor"
    if solo["descriptor"] != mixed["descriptor"] or any(x["weight"] != weight for x in arms):
        return "rank layout or checkpoint hash mismatch"
    if (solo["rows"], mixed["rows"]) != (1, 1418):
        return "unexpected armed geometry"
    if [name.removesuffix(".kd") for name in solo["symbols"]] != [kernel]:
        return "different or unobserved stock M1 dispatch"
    if not all(x["exact"] and x["reduced_exact"] and x["permutation"] and all(x["boundaries"].values()) for x in arms):
        return "exact serial, permutation, or held-out comparison failed"
    return None


def assess(run, control, followon, inventory, descriptor):
    captures = run / "target" / "captures"
    if frozen(run / "target") != frozen(control / "target"):
        raise ValueError("family observer altered frozen full logits, history, or Key")
    original_alias = run / "prior-screen.txt"
    numeric = Path(original_alias.read_text().strip()) / "target" / "captures" if original_alias.exists() else captures
    records, manifest = {}, {}
    for identifier, item in inventory["sites"].items():
        site, refs, failures = {}, {}, {}
        for rank in ("0", "1"):
            arms = [json.loads((numeric / f"family-screen-{identifier}-{label}-{rank}.json").read_text())
                    for label in LABELS]
            retry = captures / f"family-retry-{identifier}-{LABELS[0]}-{rank}.json"
            if retry.exists():
                event = json.loads(retry.read_text())
                expected = {k: arms[0][k] for k in ("input", "stock", "weight", "descriptor")}
                if {k: event[k] for k in expected} != expected:
                    raise ValueError("retried dispatch observer changed numerical witness")
                arms[0]["symbols"] = event["symbols"]
                arms[0]["dispatch_retry"] = True
            site[rank] = arms
            fail = qualify(arms, item["rank_sha256"][int(rank)], descriptor["kernel"])
            if fail:
                failures[rank] = fail
            else:
                refs[rank] = {key: arms[0][key] for key in ("descriptor", "weight")}
            for arm in arms:
                if "timing" in arm:
                    arm["median_ms"] = {key: median(v) for key, v in arm["timing"].items()}
        records[identifier] = dict(ranks=site, exclusions=failures)
        if not failures:
            manifest[identifier] = refs

    negative = False
    for rank in ("0", "1"):
        original = {}
        path = followon / "target" / "captures" / f"ie017-gdn-rank{rank}.jsonl"
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["label"] in LABELS and row["boundary"].startswith("followon-projection-"):
                original[row["label"], row["boundary"]] = row["sha256"]
        for arm, label in zip(records["6"]["ranks"][rank], LABELS, strict=True):
            if arm["input"] != original[label, "followon-projection-input"] or arm["stock"] != original[label, "followon-projection-local"]:
                raise ValueError(f"layer 6 witness changed on rank {rank}")
            negative |= arm.get("zero_order_rejected", False)
    if "6" not in manifest or not negative:
        raise ValueError("layer 6 or family wrong-order control did not qualify")
    return dict(records=records, manifest=manifest,
                exclusions=dict(Counter(v for s in records.values() for v in s["exclusions"].values())))


if __name__ == "__main__":
    run, control, followon, descriptor = map(Path, sys.argv[1:])
    inventory = json.loads((run / "inventory.json").read_text())
    result = assess(run, control, followon, inventory, json.loads(descriptor.read_text()))
    print(json.dumps(result, indent=2))
