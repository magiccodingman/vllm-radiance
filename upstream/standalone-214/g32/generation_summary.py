"""Retain exact grading and count an alternative JSON field separately."""

import hashlib
import json
import sys
from pathlib import Path


def alias(text, expected):
    try:
        obj = json.loads(text)
        ref = json.loads(expected)
        return (
            obj == {"tool": ref["name"], "arguments": ref["arguments"]}
            and type(obj["arguments"]["min_units"]) is int
        )
    except (ValueError, TypeError, KeyError):
        return False


def summarize(root):
    heldout = root / "heldout.jsonl"
    manifest = json.loads(Path(__file__).with_name("quality_manifest.json").read_text())
    if (
        hashlib.sha256(heldout.read_bytes()).hexdigest()
        != manifest["splits"]["validation"]["sha256"]
    ):
        raise ValueError("unexpected validation data")
    answers = {
        x["source"]: x["prompt"].split("<|start|>assistant to=user<|message|>")[-1]
        for x in map(json.loads, heldout.read_text().splitlines())
        if x["source"].split(".")[0] in ("math", "tools")
    }
    out = {}
    for arm in ["int8", "gi2", "gb"]:
        rows = list(
            map(
                json.loads,
                (root / "extra" / f"live{arm}-gen.jsonl").read_text().splitlines(),
            )
        )
        if (
            len(rows) != 40
            or [a["id"] for a in rows] != list(answers)
            or [a["c"] for a in rows] != [8] * 8 + [32] * 32
        ):
            raise ValueError("missing, reordered or unmatched validation cases")
        out[arm] = []
        for fam in ("math", "tools"):
            for row in rows:
                if not row["id"].startswith(fam + "."):
                    continue
                text = row.pop("content")
                if fam == "tools":
                    row["tool_alias_match"] = row["finish"] == "stop" and alias(
                        text, answers[row["id"]]
                    )
                row["digest"] = hashlib.sha256(text.encode()).hexdigest()
                out[arm].append(row)
    return out


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, allow_nan=False))
