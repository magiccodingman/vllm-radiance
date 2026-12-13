"""Verify retained layer-five inputs against the passive, probe-off capture."""

import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import read_lines
from assess_layer5_gdn_history import assess as assess_gdn
from assess_layer5_staged_live import SCHEDULE
from verify_layer0_moe_operands import verify_operand


def verify(capture, passive, candidate):
    control = assess_gdn(capture, candidate)
    observations = capture / "observations"
    report = []
    for rank in (0, 1):
        filename = f"layer5-mixed-gdn-rank-{rank}.jsonl"
        raw, stock = (read_lines(root, filename) for root in (capture, passive))
        sealed = [{name: value for name, value in event.items()
                   if name not in {"operand", "focal_start"}} for event in raw]
        if sealed != stock:
            raise ValueError(f"operand retention changed the passive GDN trace on rank {rank}")
        inputs = [event for event in raw if event["stage"] == "input"]
        verified = []
        for wave, (record, (rows, start)) in enumerate(zip(inputs, SCHEDULE, strict=True)):
            if (record["rank"], record["rows"], record["focal_start"], record["row_shape"]) != (
                    rank, rows, start, [2048]):
                raise ValueError("retained GDN input ownership or geometry changed")
            verified.append(verify_operand(capture, rank, wave, record, prefix="layer5-gdn"))
        weight_path = observations / f"layer5-gdn-weight-qkvz-rank-{rank}.json"
        info = weight_path.stat()
        if weight_path.is_symlink() or info.st_mode & 0o077 or not 0 < info.st_size <= 4096:
            raise ValueError("invalid native layer-five QKVZ descriptor custody")
        weight = json.loads(weight_path.read_bytes())
        if (weight["rank"], weight["layer"], weight["stage"], weight["shape"], weight["dtype"]) != (
                rank, 5, "qkvz", [6144, 2048], "torch.bfloat16"):
            raise ValueError("native layer-five QKVZ descriptor changed")
        report.append({"rank": rank, "weight": weight, "inputs": verified})
    return {"capture": capture.name, "passive": passive.name, "candidate": candidate.name,
            "exact_probe_off_wires": control["exact_probe_off_wires"], "ranks": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "passive", "candidate"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.capture, args.passive, args.candidate), indent=2))
