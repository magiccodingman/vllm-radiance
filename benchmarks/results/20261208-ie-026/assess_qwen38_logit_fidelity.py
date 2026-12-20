"""Localize held-out serial raw-logit drift using a sealed observer-off repeat."""

import argparse
import json
from pathlib import Path

from assess_qwen38_holdout_decoder import require
from assess_qwen38_native_verifier import load_steps


def compare(reference, candidate, rank):
    before, after = (load_steps(root, "control", rank) for root in (reference, candidate))
    require(len(before) == len(after) == 4
            and all(len(step["rows"]) == 1 for step in (*before, *after)),
            "unexpected serial trace geometry")
    results = []
    for old, new in zip(before, after, strict=True):
        left, right = old["rows"][0], new["rows"][0]
        require(left["position"] == right["position"] and old["step"] == new["step"],
                "serial trace position changed")
        results.append({
            "position": left["position"],
            "logits_exact": left["logits_sha256"] == right["logits_sha256"],
            "hidden_exact": left["hidden_sha256"] == right["hidden_sha256"],
            "other_fields_exact": {
                key: left.get(key) == right.get(key)
                for key in sorted((left.keys() | right.keys()) - {"logits_sha256", "hidden_sha256"})
            },
            "step_fields_exact": {k: v for k, v in old.items() if k != "rows"}
            == {k: v for k, v in new.items() if k != "rows"},
        })
    frames = Path("capture/control") / f"layers-rank{rank}.jsonl"
    return {"rank": rank,
            "decoder_trace_exact": (reference / frames).read_bytes() == (candidate / frames).read_bytes(),
            "positions": results}


def grade(reference, observed, repeat):
    for run in (reference, observed, repeat):
        require((run / "exit-status.txt").read_text().strip() == "0"
                and not (run / "watchdog-stop").exists(), "guarded run or endpoint restoration failed")
        stream = json.loads((run / "restored-stream.json").read_text())
        require(stream["done"] and stream["content_chunks"] > 0 and stream["finish_events"] == 1,
                "endpoint restoration failed")
    original, cloned = ((run / "target/inputs.sha256").read_text().replace(str(run) + "/", "")
                        for run in (reference, repeat))
    require(original == cloned and all((reference / file).read_bytes() == (repeat / file).read_bytes()
                                       for file in ("run.sh", "stream.py")),
            "observer-off repeat changed sealed inputs or run scripts")
    comparisons = []
    for a, b in ((reference, observed), (reference, repeat), (repeat, observed)):
        comparisons.append({
            "reference": a.name, "candidate": b.name,
            "wire_exact": (a / "control.json").read_bytes() == (b / "control.json").read_bytes(),
            "ranks": [compare(a, b, rank) for rank in (0, 1)],
        })
    return {"observer_off_seal_exact": True, "comparisons": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "observed", "repeat"):
        parser.add_argument(name, type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
