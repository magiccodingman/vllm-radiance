"""Prepare the next passive GDN trace from a completed probe-off candidate."""

import argparse
import json
from pathlib import Path

from stage_layer5_gdn_history import stage
from stage_layer5_staged_candidate import copy_sealed_inputs, digest


def prepare(reference, target, *, retain_qkvz=False):
    if (target.parent != reference.parent or not target.name.startswith("ie026-a12-layer5-gdn-")
            or any(target.iterdir())):
        raise ValueError("GDN trace requires empty sibling scratch")
    if ((reference / "exit-status.txt").read_text().strip() != "0"
            or not (reference / "restored-stream.json").stat().st_size):
        raise ValueError("probe-off candidate failed or was not restored")
    report = json.loads((reference / "analysis/candidate-assessment.json").read_bytes())
    if (report["run"] != reference.name or report["mode"] != "candidate"
            or len(report["wires"]) != 6 or len(report["ranks"]) != 2
            or any(len(rank["receipts"]) != 6 for rank in report["ranks"])):
        raise ValueError("baseline candidate assessment is incomplete")
    inputs = copy_sealed_inputs(reference, target)
    for relative in ("target/compose.yml", "run.sh"):
        path = target / relative
        text = path.read_text()
        if text.count(reference.name + "-target") != 1:
            raise ValueError(f"ambiguous candidate container name in {relative}")
        path.write_text(text.replace(reference.name, target.name))
    observer = target / "ie026_qwen4_prefill_boundary.py"
    observer.write_text(stage(observer.read_bytes(), retain_qkvz=retain_qkvz))
    runner = target / "run.sh"
    anchor = 'touch "$r/observations/qsa-layer5-attention-combine-replay-enabled"\n'
    code = runner.read_text()
    if code.count(anchor) != 1:
        raise ValueError("ambiguous layer-five observation marker")
    markers = 'touch "$r/observations/qsa-layer5-gdn-history-enabled"\n'
    if retain_qkvz:
        markers += 'touch "$r/observations/qsa-layer5-gdn-qkvz-operands-enabled"\n'
    runner.write_text(code.replace(anchor, anchor + markers))
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--retain-qkvz", action="store_true")
    args = parser.parse_args()
    prepare(args.reference.resolve(strict=True), args.target.resolve(strict=True),
            retain_qkvz=args.retain_qkvz)
