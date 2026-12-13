"""Authenticate paired layer-two captures and grade the existing convolution models."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from assess_qwen38_conv_arithmetic import compare
from assess_qwen38_holdout_decoder import require
from assess_qwen38_holdout_norm_causal import grade as grade_norm


def grade(root, serial_ref, verifier_ref):
    causal = grade_norm(root, serial_ref)
    old_causal = grade_norm(verifier_ref, serial_ref)
    result = []
    for mode, reference in (("control", serial_ref), ("mtp", verifier_ref)):
        require((root / f"{mode}.json").read_bytes() == (reference / f"{mode}.json").read_bytes(),
                f"{mode} wire receipt changed with private capture")
        for rank in (0, 1):
            for name in (f"rank{rank}.jsonl", f"layers-rank{rank}.jsonl", f"gdn2-rank{rank}.jsonl"):
                trace = Path("capture") / mode / name
                require((root / trace).read_bytes() == (reference / trace).read_bytes(),
                        f"{mode} trace changed with private capture: {name}")
    require(causal["ranks"] == old_causal["ranks"], "live causal boundary assessment changed")
    for rank in (0, 1):
        row = compare(root, rank, 12, layer=2)
        require(row["native_different_words"] > 0, "capture no longer exhibits the split-convolution mismatch")
        row["captures"] = {
            mode: sha256((root / "capture" / mode / f"conv-rank{rank}-pos12.pt").read_bytes()).hexdigest()
            for mode in ("control", "mtp")
        }
        result.append(row)
    return {
        "run": root.name, "serial_reference": serial_ref.name, "verifier_reference": verifier_ref.name,
        "frozen_trace_exact": True, "restored_stream": causal["restored_stream"], "layer": 2,
        "scope": "CPU arithmetic models, not device SiLU instruction reproduction", "rows": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "serial_ref", "verifier_ref"):
        parser.add_argument(name, type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
