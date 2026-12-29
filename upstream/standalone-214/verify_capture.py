"""Check a complete paired campaign, including physical fan-in, before reporting."""

import json
import sys
from pathlib import Path

import boundary
import gate
import segment_gate
import stream_gate
import wide_gate
import window_gate
from continuations import compare


def verify(root, prefix):
    def capture(panel, mode):
        return root / (prefix + panel + mode)

    def both(panel):
        return [capture(panel, mode) / "results" for mode in ("off", "auto")]

    for panel in ("s", "e", "segments", "window", "continuations", "heldout", "wide", "fan"):
        a, b = both(panel)
        if a.samefile(b):
            raise ValueError("identical captures")
        for path in (a, b):
            logs = (path.parent / "server.log").read_text().splitlines()
            if not logs or any(
                line.startswith("E ") or "finish=error" in line for line in logs
            ):
                raise ValueError(f"server error or missing logs in {path.parent}")
    result = {}
    for panel in ("continuations", "heldout"):
        result[panel] = gate.evaluate(*both(panel), panel == "heldout")
    for panel in ("wide", "fan"):
        left, right = [
            wide_gate.read(p.parent, panel == "fan", i == 1)
            for i, p in enumerate(both(panel))
        ]
        checks = [
            wide_gate.repeats(left),
            wide_gate.repeats(right),
            compare(zip(left, right, strict=True)),
        ]
        result[panel] = dict(
            checks=checks,
            passed=all(
                c["pairs"] == c["identical_ids"] == c["identical_top5"] for c in checks
            ),
        )
    failed = boundary.compare(both("e"))
    result["boundary"] = dict(failures=failed, passed=not failed)
    failed = boundary.compare(both("segments"), segment_gate.LENGTHS)
    result["segments"] = dict(failures=failed, passed=not failed)
    failed = boundary.compare(both("window"), window_gate.LENGTHS)
    result["window"] = dict(failures=failed, passed=not failed)
    result["stream"] = stream_gate.paired(
        *(map(json.loads, p.read_text().splitlines()) for p in both("s"))
    )
    result["passed"] = all(row["passed"] for row in result.values())
    return result


if __name__ == "__main__":
    root, prefix = sys.argv[1:]
    record = verify(Path(root), prefix)
    print(json.dumps(record, indent=2))
    raise SystemExit(int(not record["passed"]))
