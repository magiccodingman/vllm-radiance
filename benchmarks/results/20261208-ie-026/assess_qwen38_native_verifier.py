"""Locate target-hidden and raw-logit divergence with a matched committed prefix."""
import json
from pathlib import Path
import sys


def load_steps(root, mode, rank):
    path = root / "capture" / mode / f"rank{rank}.jsonl"
    steps = [json.loads(line) for line in path.read_text().splitlines()]
    if not steps or any(row["rank"] != rank or row["step"] != i for i, row in enumerate(steps)):
        raise ValueError("missing observer admission or invalid rank/step receipt")
    return steps


def analyze(root, rank):
    control = load_steps(root, "control", rank)
    mtp = load_steps(root, "mtp", rank)
    rows = [r for step in control for r in step["rows"]]
    start = rows[0]["position"]
    positions = {row["position"]:row for row in rows}
    if len(positions)!=len(rows) or sorted(positions)!=list(range(start,start+len(rows))):
        raise ValueError("target-only arm must cover each logical position exactly once")
    stop = start + 13
    comparisons = []
    for step in mtp:
        last = None
        for row in step["rows"]:
            pos = row["position"]
            if last is not None and pos != last + 1:
                raise ValueError("MTP verifier did not preserve position order")
            last = pos
            target = positions.get(pos)
            # Later rows depend on this draft input. Reject the entire suffix
            # of a proposal as soon as it departs from the target history.
            if pos > stop or target is None or target["token"]!=row["token"]:
                break
            has_logits = "logits_sha256" in row and "logits_sha256" in target
            comparisons.append({"generated_index":pos-start,"verification_rows":len(step["rows"]),
                                "hidden_exact":row["hidden_sha256"]==target["hidden_sha256"],
                                "logits_exact":row["logits_sha256"]==target["logits_sha256"] if has_logits else None,
                                "top_token_exact":row["top_ids"][0]==target["top_ids"][0] if has_logits else None})
    if not any(row["generated_index"]==13 and row["verification_rows"]>1 for row in comparisons):
        raise ValueError("observer missed the first divergent output in a matched verification cohort")
    return {"matched_prefix_rows":comparisons,"rank":rank}


def main():
    root=Path(sys.argv[1])
    if not all(json.loads((root/f"{mode}.json").read_text())["frozen_wire"] for mode in ("control","mtp")):
        raise ValueError("frozen wire fidelity gate failed")
    print(json.dumps([analyze(root, rank) for rank in (0,1)],indent=2))


if __name__=="__main__":
    main()
