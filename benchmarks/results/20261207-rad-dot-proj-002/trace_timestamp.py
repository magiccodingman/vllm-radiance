"""Compare Timestamp's native scheduled geometry at each forced decision."""
import json
from pathlib import Path
import sys


def trace(root, fidelity):
    # Reuse the original authenticated history and full coverage checker.
    ie015 = Path(__file__).resolve().parents[1] / "20261206-ie-015"
    sys.path.insert(0, str(ie015))
    from assess_deferred import paired_replay, rows

    out = []
    for record in json.loads(fidelity.read_text())["fidelity_verified_cross_mode_comparisons"]:
        signatures = []
        for lane, tag in zip(("target", "width-three"), (record["target"], record["width_three"]), strict=True):
            directory = root / lane
            evidence = directory / "evidence"
            views = [rows(evidence / f"head-input-rank-{rank}.jsonl") for rank in (0, 1)]
            result, _, _ = paired_replay(directory, tag, rows(evidence / "raw-logits.jsonl"), views)
            signatures.append(result[1])
        a, b = signatures
        if a[:2] != b[:2] or [p for p, _ in a[-1]] != [p for p, _ in b[-1]]:
            raise ValueError("Timestamp comparisons did not bind the exact same forced history")
        out.append({
            "target": record["target"], "width_three": record["width_three"],
            "positions": [
                {"position": left[0], "logit_exact": left == right,
                 "head_inputs_exact": [x[i] == y[i] for x, y in zip(a[-2], b[-2], strict=True)],
                 "target_steps": steps_covering(a[4], left[0]),
                 "width_three_steps": steps_covering(b[4], left[0])}
                for i, (left, right) in enumerate(zip(a[-1], b[-1], strict=True))
            ],
        })
    if not out:
        raise ValueError("missing probe-fidelity-qualified Timestamp evidence")
    return out


def steps_covering(steps, position):
    return [
        [{"role": role, "before": lo, "rows": count, "drafts": drafts}
         for role, lo, count, drafts, _ in step]
        for step in steps if any(r == 1 and lo <= position < lo + count for r, lo, count, _, _ in step)
    ]


if __name__ == "__main__":
    print(json.dumps(trace(*map(Path, sys.argv[1:])), indent=2))
