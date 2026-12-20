"""Compare native boundary observations only after probe-off wire/logit fidelity."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent /
                       "20261207-rad-dot-tstamp-003"))
from assess_timestamp import collect, controls, load_rows
from qwen_r9700_lab.natural_telemetry import exact_native_id

LABELS = ("mixed-0", "solo-0", "solo-trace", "mixed-trace", "mixed-1", "solo-1", "short-trace")


def observe(rows, owner, position):
    return [row for row in rows
            if row["position"] == position and exact_native_id(row["request"], owner)]


def boundaries(left, right):
    def identity(row):
        return row["layer"], row["boundary"], row["token"]

    a, b = [identity(row) for row in left], [identity(row) for row in right]
    if not a or a != b:
        raise ValueError("native boundary order or token differs")
    return [
        {"layer": x["layer"], "boundary": x["boundary"], "exact": x["sha256"] == y["sha256"],
         "solo": x["sha256"], "mixed": y["sha256"]}
        for x, y in zip(left, right, strict=True)
    ]


def main(run):
    root = run / "target"
    raw = [load_rows(root / "evidence" / name) for name in
           ("raw-logits.jsonl", "head-input-rank-0.jsonl", "head-input-rank-1.jsonl")]
    cases = {}
    owners = {}
    failures = {}
    for label in LABELS:
        try:
            if int((root / f"{label}.exit").read_text()) != 0:
                raise ValueError("case exited nonzero")
            data = json.loads((root / f"{label}.json").read_text())
            owners[label] = "ie004-" + data[-1]["key"]
            # collect binds both request owners, source histories, prompt cache
            # and committed raw vocabulary records. Shortening affects Key only.
            cases[label] = collect(root, label, raw, mixed=not label.startswith("solo-"))
        except (ValueError, OSError) as error:
            failures[label] = str(error)
    frozen = comparisons(cases)
    result = {"cases": cases, "failures": failures, "probe_fidelity": frozen}
    if not all(frozen.values()):
        return result
    pairs = [("solo-trace", "mixed-trace")]
    if "short-trace" in cases:
        pairs.append(("solo-trace", "short-trace"))
    result["boundaries"] = {}
    result["state"] = {}
    for rank in range(2):
        observations = load_rows(root / "captures" / f"rank-{rank}.jsonl")
        state_path = root / "captures" / f"state-rank-{rank}.jsonl"
        state = load_rows(state_path) if state_path.exists() else []
        for a, b in pairs:
            for pos in (12297, 12298):
                key = f"{b}:{pos}:rank{rank}"
                left, right = [observe(observations, owners[l], pos) for l in (a, b)]
                try:
                    result["boundaries"][key] = boundaries(left, right)
                except ValueError as error:
                    result["boundaries"][key] = {"error": str(error)}
                result["state"][key] = [
                    [{k: row[k] for k in ("kind", "phase", "sha256") if k in row}
                     for row in observe(state, owners[label], pos)]
                    for label in (a, b)
                ]
    return result


def comparisons(cases):
    def exact(label, reference):
        if label not in cases or reference not in cases:
            return False
        a, b = cases[label], cases[reference]
        return (a["wire"] == b["wire"] and
                all(r["logit_exact"] and all(r["head_exact"]) for r in controls(a, b)) and
                [r["steps"] for r in a["rows"]] == [r["steps"] for r in b["rows"]])

    return {"solo_repeat": exact("solo-1", "solo-0"),
            "mixed_repeat": exact("mixed-1", "mixed-0"),
            "solo_probe": exact("solo-trace", "solo-0"),
            "mixed_probe": exact("mixed-trace", "mixed-0")}


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2))
