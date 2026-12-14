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


def grade(root, reference, layer=2, verifier_ref=None):
    verifier_ref = verifier_ref or reference
    result = grade_convolution(root, reference, layer=layer, reuse_verifier=layer not in (9, 10, 12, 13, 14, 16, 17),
                               verifier_ref=verifier_ref)
    if verifier_ref != reference:
        result["verifier_reference"] = verifier_ref.name
    archive_name = {4: "layer4-assessment.json", 5: "layer5-grade.json", 6: "layer6-assessment.json", 8: "layer8-grade.json"}.get(layer)
    archived = json.loads((reference / archive_name).read_text()) if archive_name else None
    archive_rows = archived["rows" if layer in (4, 6) else "ranks"] if archived else ()
    for row in result["ranks"]:
        rank = row["rank"]
        position = row["position"]
        before, after, verifier = (
            normalized_frame(read_frames(path, mode, rank)[1], position)
            for path, mode in ((reference, "control"), (root, "control"), (verifier_ref, "mtp"))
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
        if layer == 5:
            from assess_qwen38_holdout_gdn0 import selected_sites

            record = json.loads((root / "capture" / "control" / f"norm12-l5-applied-rank{rank}.json").read_text())
            target = selected_sites(rows(reference, "mtp", rank, layer=5)[1], position)
            require(record == {"rank": rank, "layer": 5, "position": position,
                               "output": target["input"][0], "residual_exact": True}
                    and row["stages_exact_to_mtp"]["input"], "normalization intervention did not reach the GDN input")
            row["canonical_normalization_verified"] = True
        if layer in (9, 10, 12, 13, 14, 16, 17):
            require((root / "mtp.json").read_bytes() == (verifier_ref / "mtp.json").read_bytes(),
                    "paired verifier wire changed")
            verifier = load(root, verifier_ref, "mtp", rank, layer=layer)
            private = root / "capture" / "mtp" / f"rec12-mtp-rank{rank}.pt"
            row["verifier_recurrence_capture_sha256"] = sha256(private.read_bytes()).hexdigest()
            row["recurrence_comparison"] = compare(serial, verifier)
        if archived is not None:
            verifier = load(reference, reference, "mtp", rank, layer=layer)
            private = reference / "capture" / "mtp" / f"rec12-mtp-rank{rank}.pt"
            captured = archive_rows[rank]
            require(captured["rank"] == rank and archived["frozen_trace_exact"]
                    and captured["verifier_recurrence_capture"] == sha256(private.read_bytes()).hexdigest(),
                    "verifier state changed since frozen trace validation")
            row["recurrence_comparison"] = compare(serial, verifier)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "reference"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer", type=int, choices=(2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17), default=2)
    parser.add_argument("--verifier-ref", type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
