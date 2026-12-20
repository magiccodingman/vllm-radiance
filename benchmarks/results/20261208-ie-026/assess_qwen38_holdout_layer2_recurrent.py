"""Compare paired live layer-two recurrent state with authenticated trace custody."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from assess_qwen38_holdout_decoder import require
from assess_qwen38_holdout_norm_causal import grade as grade_norm
from assess_qwen38_holdout_recurrent import compare, load


def grade(verifier, serial, frozen_verifier, frozen_serial):
    candidate = grade_norm(verifier, frozen_serial)
    frozen = grade_norm(frozen_verifier, frozen_serial)
    require(candidate["ranks"] == frozen["ranks"] and
            candidate["marked_wire_exact_to_stock"] == frozen["marked_wire_exact_to_stock"],
            "recurrence observer changed the archived causal result")
    require((verifier / "mtp.json").read_bytes() == (frozen_verifier / "mtp.json").read_bytes(),
            "verifier wire changed")
    serial_grade = json.loads((serial / "layer2-grade.json").read_text())
    require(serial_grade["layer"] == 2, "wrong serial grade layer")
    outcomes = []
    for rank in (0, 1):
        left = load(serial, serial, "control", rank, layer=2)
        right = load(verifier, frozen_verifier, "mtp", rank, layer=2)
        paths = [root / "capture" / mode / f"rec12-{mode}-rank{rank}.pt"
                 for root, mode in ((serial, "control"), (verifier, "mtp"))]
        left_hash, right_hash = (sha256(path.read_bytes()).hexdigest() for path in paths)
        row = serial_grade["ranks"][rank]
        require(row["rank"] == rank and row["position"] == 12
                and row["serial_recurrence_capture_sha256"] == left_hash,
                "serial state changed since causal validation")
        outcomes.append(dict(rank=rank, serial_capture=left_hash, verifier_capture=right_hash,
                             **compare(left, right)))
    return dict(verifier=verifier.name, serial=serial.name, frozen_verifier=frozen_verifier.name,
                frozen_serial=frozen_serial.name, restored_stream=candidate["restored_stream"],
                layer=2, position=12, ranks=outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("verifier", "serial", "frozen_verifier", "frozen_serial"):
        parser.add_argument(name, type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
