"""Grade the held-out convolution correction and its serial recurrence witness."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from assess_qwen38_decoder_prefix import normalized_frame, read_frames
from assess_qwen38_gdn0 import rows
from assess_qwen38_holdout_conv_live import grade as grade_convolution
from assess_qwen38_holdout_decoder import require
from assess_qwen38_holdout_recurrent import compare, load


def grade(root, reference, layer=2):
    result = grade_convolution(root, reference, layer=layer, reuse_verifier=True)
    archived = (json.loads((reference / "layer4-assessment.json").read_text())
                if layer == 4 else None)
    for row in result["ranks"]:
        rank = row["rank"]
        position = row["position"]
        before, after, verifier = (
            normalized_frame(read_frames(path, mode, rank)[1], position)
            for path, mode in ((reference, "control"), (root, "control"), (reference, "mtp"))
        )
        require(all(before["layers"][i] == after["layers"][i] == verifier["layers"][i]
                    for i in range(layer)), "earlier corrected layers changed")
        states = rows(root, "control", rank, layer=layer)[1]["states"]
        require(states.get("heldout_conv_applied") is True
                and states.get("heldout_recurrent_applied") is not True,
                "wrong held-out convolution intervention")
        # Bind the private tensor payload to the trace from this causal arm.
        # The original arm serves as the independent control in grade_convolution.
        serial = load(root, root, "control", rank, layer=layer)
        path = root / "capture" / "control" / f"rec12-control-rank{rank}.pt"
        row["serial_recurrence_capture_sha256"] = sha256(path.read_bytes()).hexdigest()
        if archived is not None:
            verifier = load(reference, reference, "mtp", rank, layer=layer)
            private = reference / "capture" / "mtp" / f"rec12-mtp-rank{rank}.pt"
            captured = archived["rows"][rank]
            require(captured["rank"] == rank and archived["frozen_trace_exact"]
                    and captured["verifier_recurrence_capture"] == sha256(private.read_bytes()).hexdigest(),
                    "verifier state changed since frozen trace validation")
            row["recurrence_comparison"] = compare(serial, verifier)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "reference"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer", type=int, choices=(2, 4), default=2)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
