"""Prepare QKVZ substitution from the checksum-sealed, verified serving no-op."""

import argparse
import json
from pathlib import Path

from stage_layer5_staged_candidate import copy_sealed_inputs, digest


NOOP_MARKER = 'printf "%s\\n" noop > "$r/observations/qsa-layer5-gdn-qkvz-intervene-enabled"'
CANDIDATE_MARKER = NOOP_MARKER.replace(" noop ", " candidate ")


def stage(noop, target):
    if (target.parent != noop.parent or any(target.iterdir())
            or not target.name.startswith("ie026-a12-layer5-gdn-qkvz-candidate-")):
        raise ValueError("QKVZ candidate requires new empty sibling scratch")
    if ((noop / "exit-status.txt").read_text().strip() != "0"
            or not (noop / "restored-stream.json").stat().st_size):
        raise ValueError("QKVZ no-op did not restore cleanly")
    report = json.loads((noop / "analysis/qkvz-noop-assessment.json").read_bytes())
    if (report["mode"] != "noop" or report["run"] != noop.name or len(report["wires"]) != 6
            or [arm["rank"] for arm in report["ranks"]] != [0, 1]
            or any(len(arm["readbacks"]) != 5 for arm in report["ranks"])):
        raise ValueError("QKVZ no-op evidence is incomplete")
    inputs = copy_sealed_inputs(noop, target)
    for relative in ("target/compose.yml", "run.sh"):
        file = target / relative
        data = file.read_text()
        if data.count(noop.name + "-target") != 1:
            raise ValueError(f"ambiguous no-op container location in {relative}")
        data = data.replace(noop.name, target.name)
        if relative == "run.sh":
            if data.count(NOOP_MARKER) != 1:
                raise ValueError("missing sealed no-op marker")
            data = data.replace(NOOP_MARKER, CANDIDATE_MARKER)
        file.write_text(data)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("noop", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    stage(args.noop.resolve(strict=True), args.target.resolve(strict=True))
