"""Summarize isolated serving evidence without copying prompts or responses."""

import hashlib
import json
from pathlib import Path


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def history(p):
    waves = {}
    for tag in (
        "first",
        "repeat",
        "follow",
        "solo",
        "mixed",
        "reversed",
        "mixed_again",
    ):
        v = load(p / f"{tag}.json")
        rows = v["rows"]
        if any(r["usage"]["completion_tokens"] != 64 for r in rows):
            raise ValueError(tag)
        waves[tag] = {
            "by_prompt": {r["prompt_sha"]: digest(r["output"]) for r in rows},
            "counts": v["counts"],
        }
        if len(waves[tag]["by_prompt"]) != len(rows):
            raise ValueError("prompt collision")

    def outputs(tag):
        return waves[tag]["by_prompt"]

    if outputs("first").keys() != outputs("repeat").keys() or any(
        outputs(tag).keys() != outputs("mixed").keys()
        for tag in ("reversed", "mixed_again")
    ):
        raise ValueError("history drift")
    fixed = []
    for i in range(4):
        rows = load(p / f"fixed{i}.json")
        if len(rows) != 4:
            raise ValueError(i)
        for r in rows:
            choice = r["result"]["choices"][0]
            lp = choice.get("logprobs") or {}
            fixed.append(
                {
                    "request": digest(json.dumps(r["input"], sort_keys=True)),
                    "output": digest(
                        json.dumps([choice["text"], lp.get("tokens")], sort_keys=True)
                    ),
                    "distribution": digest(json.dumps(lp, sort_keys=True)),
                }
            )
    return {
        "waves": waves,
        "fixed": fixed,
        "repeat": outputs("first") == outputs("repeat"),
        "mixed_reverse_equal": sum(
            v == outputs("reversed")[k] for k, v in outputs("mixed").items()
        ),
        "mixed_repeat_equal": sum(
            v == outputs("mixed_again")[k] for k, v in outputs("mixed").items()
        ),
        "solo_in_mixed": all(
            outputs("mixed")[k] == v for k, v in outputs("solo").items()
        ),
    }


def apps(p):
    grades = {k: v["result"] for k, v in load(p / "tasks.json").items()}
    extras = load(p / "extra-grades.json")
    if len(grades) != 11 or len(extras) != 24 or grades.keys() & extras.keys():
        raise ValueError("task count")
    tasks = {}
    for k, grade in (grades | extras).items():
        row = load(p / f"{k}.json")
        choice = row["result"]["choices"][0]
        tasks[k] = {
            "grade": grade,
            "finish": choice["finish_reason"],
            "tokens": row["result"]["usage"]["completion_tokens"],
            "panel": row.get("panel_sha", row.get("digest")),
            "output": digest(choice["text"]),
            "counters": row["counters"],
        }
    return {"passed": sum(v["grade"] == "pass" for v in tasks.values()), "tasks": tasks}


def report(prefix, mode, root=Path("reports")):
    out = {}
    for tp in (1, 2):
        if mode == "vision":
            p = root / f"{prefix}-trial-{tp}-15-vision-1"
            for color in ("red", "green", "blue"):
                answer = load(p / f"{color}.json")["choices"][0]["message"]["content"]
                out[f"{tp}-{color}"] = answer.lower().strip().rstrip(".") == color
            continue
        for variant in ("base", "trial"):
            tag = f"{tp}-{variant}"
            a, b = [
                (history if mode == "history" else apps)(
                    root / f"{prefix}-{variant}-{tp}-{w}-{mode}-1"
                )
                for w in (0, 15)
            ]
            out[tag] = {"target": a, "adaptive": b}
            if mode == "history":
                pairs = list(zip(a["fixed"], b["fixed"], strict=True))
                if not all(x["request"] == y["request"] for x, y in pairs):
                    raise ValueError("fixed request")
                for key in ("output", "distribution"):
                    out[tag][f"same_fixed_{key}"] = sum(
                        x[key] == y[key] for x, y in pairs
                    )
                out[tag]["wave_equal"] = {
                    k: v["by_prompt"] == b["waves"][k]["by_prompt"]
                    for k, v in a["waves"].items()
                }
            else:
                if any(
                    not v["panel"] or v["panel"] != b["tasks"][k]["panel"]
                    for k, v in a["tasks"].items()
                ):
                    raise ValueError("panel mismatch")
                out[tag]["changed_grades"] = [
                    k
                    for k, v in a["tasks"].items()
                    if v["grade"] != b["tasks"][k]["grade"]
                ]
                out[tag]["same_outputs"] = sum(
                    v["output"] == b["tasks"][k]["output"]
                    for k, v in a["tasks"].items()
                )
    return out


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("prefix")
    p.add_argument("mode", choices=("vision", "history", "apps"))
    args = p.parse_args()
    print(json.dumps(report(args.prefix, args.mode), indent=2))
