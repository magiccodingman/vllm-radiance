"""Report strict natural completion comparisons without copying text or prompts."""
import json
import sys
from itertools import combinations, product
from pathlib import Path


def panel(folder, mode, role):
    rows = [json.loads((folder / mode / f"{i}.json").read_text())[role] for i in range(3)]
    for row in rows:
        ids = row["token_ids"]
        if not ids or len(ids) > 128 or len(row["logprobs"]["top_logprobs"]) != len(ids):
            raise ValueError("missing token evidence")
        if not row["prompt_token_ids"] or row["finish_reason"] not in ("length", "stop"):
            raise ValueError("missing prompt or incomplete finish")
    return rows


def check(pairs):
    results = []
    for left, right in pairs:
        if left["prompt_token_ids"] != right["prompt_token_ids"]:
            raise ValueError("different input tokens")
        fields = [k for k in ("token_ids", "text", "finish_reason") if left[k] != right[k]]
        item = {"changed": fields}
        if "token_ids" in fields:
            a, b = left["token_ids"], right["token_ids"]
            pos = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            item["first_index"] = pos
            if pos < min(len(a), len(b)):
                item["ids"] = [a[pos], b[pos]]
                item["margins"] = []
                for row in (left, right):
                    top = sorted(row["logprobs"]["top_logprobs"][pos].values(), reverse=True)
                    item["margins"].append(top[0] - top[1])
        results.append(item)
    return {"pairs": len(results), "exact": sum(not r["changed"] for r in results),
            "results": results}


def assess(root):
    folder = root / "parameter"
    panels = {name: panel(folder, mode, role) for name, mode, role in (
        ("solo", "solo", "focal"), ("grouped", "grouped", "focal"), ("peer", "grouped", "peer"))}
    result = {k: check(combinations(rows, 2)) for k, rows in panels.items()}
    result["solo_vs_grouped"] = check(product(panels["solo"], panels["grouped"]))
    result["finish"] = {k: [r["finish_reason"] for r in rows] for k, rows in panels.items()}
    result["run"] = root.resolve().name
    return result, panels


if __name__ == "__main__":
    target, a = assess(Path(sys.argv[1]))
    candidate, b = assess(Path(sys.argv[2]))
    print(json.dumps({"target": target, "candidate": candidate,
                      "cross": {k: check(product(a[k], b[k])) for k in a}},
                     indent=2, allow_nan=False))
