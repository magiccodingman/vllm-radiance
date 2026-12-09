"""Compare expanded and cleaned focal arms to the immutable exact reference."""
import json
from pathlib import Path
import sys

from assess_integration import collect, controls, load_rows, peer

MODES = ("gate", "gate-repeat", "clean")


def observations(root, raw, mode):
    return {arm: collect(root, f"{arm}-{mode}-trace", raw) for arm in ("solo", "mixed")}


def data(root):
    return [load_rows(root / "evidence" / path) for path in
            ("raw-logits.jsonl", "head-input-rank-0.jsonl", "head-input-rank-1.jsonl")]


def compare_peer(reference, observed):
    if [row[0] for row in reference] != [row[0] for row in observed]:
        raise ValueError("mismatched peer positions")
    return [
        dict(position=pos, logit_exact=logit == ref_logit,
             head_exact=[rank0 == ref_rank0, rank1 == ref_rank1])
        for (_, ref_logit, ref_rank0, ref_rank1), (pos, logit, rank0, rank1)
        in zip(reference, observed, strict=True)
    ]


def first_boundaries(rows, mode):
    arms = []
    for arm in ("solo", "mixed"):
        result = {}
        for item in rows:
            if item["label"] != f"{arm}-{mode}-trace" or "boundary" not in item:
                continue
            position = item["position"]
            key = item["layer"], item["boundary"]
            view = result.setdefault(position, {})
            if key in view:
                raise ValueError("duplicate layer boundary at absolute position")
            view[key] = item["sha256"]
        arms.append(result)
    solo, mixed = arms
    return {position: next((key for key in a if key in mixed[position] and a[key] != mixed[position][key]), None)
            for position, a in solo.items() if position in mixed}


def evaluate(run, established):
    root, old = run / "target", established / "target"
    raw, old_raw = data(root), data(old)
    expected = observations(old, old_raw, "gate")
    actual = {mode: observations(root, raw, mode) for mode in MODES}
    control_exact = actual["gate"] == expected
    keys = {mode: peer(root, "mixed-" + mode + "-trace", raw) for mode in MODES}
    key_ref = peer(old, "mixed-gate-trace", old_raw)
    outcome = dict(
        single_position_control_exact=control_exact,
        logits={mode: dict(solo_vs_mixed=controls(value["solo"], value["mixed"]),
                           solo_vs_original=controls(expected["solo"], value["solo"]),
                           mixed_vs_original=controls(expected["solo"], value["mixed"]))
                for mode, value in actual.items()},
        key_matches_reference={mode: value == key_ref for mode, value in keys.items()},
        key_by_position={mode: compare_peer(key_ref, value) for mode, value in keys.items()},
        clean_equals_instrumented=actual["gate-repeat"] == actual["clean"] and keys["gate-repeat"] == keys["clean"],
        ranks={},
    )
    for rank in range(2):
        rows = load_rows(root / "captures" / f"ie017-dispatch-rank{rank}.jsonl")
        counts = {}
        for family, prefix in (("gdn", "family-active"), ("shared", "ie022-active")):
            for path in (root / "captures").glob(f"{prefix}-*-gate-repeat-trace-{rank}-p*.json"):
                label, position = path.stem.rsplit("-", 1)
                arm = "solo" if "-solo-" in label else "mixed"
                value = json.loads(path.read_text())
                current = counts.setdefault(f"{family}/{arm}/{position}", dict(rows=value["rows"], sites=0, mismatches=0))
                current["sites"] += 1
                current["mismatches"] += not value["exact"]
        moe = load_rows(root / "captures" / f"ie017-gdn-rank{rank}.jsonl")
        moe_matches = {}
        for mode in MODES:
            named = []
            for arm in ("solo", "mixed"):
                found = [x for x in moe if x["label"] == f"{arm}-{mode}-trace"
                         and x["boundary"].startswith("moe-followon-")]
                values = {}
                for item in found:
                    values.setdefault(item["boundary"], []).append(item["sha256"])
                named.append(values)
            a, b = named
            moe_matches[mode] = {k: a[k] == b[k] for k in sorted(a.keys() & b.keys())}
        outcome["ranks"][rank] = dict(moe_matches=moe_matches, first={mode: first_boundaries(rows, mode) for mode in MODES},
                                      dispatch=counts)
    return outcome


if __name__ == "__main__":
    print(json.dumps(evaluate(*map(Path, sys.argv[1:])), indent=2))
