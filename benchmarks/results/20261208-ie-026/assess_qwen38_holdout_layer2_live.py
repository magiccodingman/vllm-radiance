"""Grade the live layer-two correction and its serial recurrence witness."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from assess_qwen38_decoder_prefix import normalized_frame, read_frames
from assess_qwen38_gdn0 import rows
from assess_qwen38_holdout_conv_live import grade as grade_convolution
from assess_qwen38_holdout_decoder import require
from assess_qwen38_holdout_recurrent import load


def grade(root, reference):
    result = grade_convolution(root, reference, layer=2, reuse_verifier=True)
    for row in result["ranks"]:
        rank = row["rank"]
        position = row["position"]
        before, after, verifier = (
            normalized_frame(read_frames(path, mode, rank)[1], position)
            for path, mode in ((reference, "control"), (root, "control"), (reference, "mtp"))
        )
        require(all(before["layers"][i] == after["layers"][i] == verifier["layers"][i]
                    for i in (0, 1)), "earlier corrected layers changed")
        states = rows(root, "control", rank, layer=2)[1]["states"]
        require(states.get("heldout_conv_applied") is True
                and states.get("heldout_recurrent_applied") is not True,
                "wrong layer-two intervention")
        # Bind the private tensor payload to the trace from this causal arm.
        # The original arm serves as the independent control in grade_convolution.
        load(root, root, "control", rank, layer=2)
        path = root / "capture" / "control" / f"rec12-control-rank{rank}.pt"
        row["serial_recurrence_capture_sha256"] = sha256(path.read_bytes()).hexdigest()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "reference"):
        parser.add_argument(name, type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
