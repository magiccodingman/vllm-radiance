"""Authenticate paired held-out captures and grade the existing convolution models."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from assess_qwen38_conv_arithmetic import compare
from assess_qwen38_holdout_decoder import require
from assess_qwen38_holdout_norm_causal import grade as grade_norm


def grade(root, serial_ref, verifier_ref, layer=2, *, shadow=None, paged_off=None):
    if layer == 2:
        causal = grade_norm(root, serial_ref)
        old_causal = grade_norm(verifier_ref, serial_ref)
    elif layer == 4 and shadow is not None and paged_off is not None:
        from assess_qwen38_holdout_paged_apply import grade as grade_paged

        causal = grade_paged(root, serial_ref, shadow, paged_off)
        require(all(row["first_unequal_layer"] == 4 and row["layer_four_convolution_operands_exact"]
                    for row in causal["ranks"]), "held-out layer-four witness changed")
        old_causal = grade_paged(verifier_ref, serial_ref, shadow, paged_off)
    elif layer == 6 and serial_ref.resolve() == verifier_ref.resolve():
        causal = json.loads((serial_ref / "family-grade.json").read_text())
        require(causal["frozen_trace_exact"] and causal["run"] == serial_ref.name
                and all(any(site["layer"] == 6 and site["first_measured_unequal"] == "convolution_split"
                            and site["convolution_operands_exact"] for site in rank["layers"])
                        for rank in causal["ranks"]), "frozen successor witness changed")
        require((root / "exit-status.txt").read_text().strip() == "0"
                and not (root / "watchdog-stop").exists(), "layer-six capture failed")
        causal["restored_stream"] = json.loads((root / "restored-stream.json").read_text())
        stream = causal["restored_stream"]
        require(stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
                "experimental endpoint restoration failed")
        old_causal = causal
    else:
        raise ValueError("unsupported layer or missing frozen reference")
    result = []
    for mode, reference in (("control", serial_ref), ("mtp", verifier_ref)):
        require((root / f"{mode}.json").read_bytes() == (reference / f"{mode}.json").read_bytes(),
                f"{mode} wire receipt changed with private capture")
        for rank in (0, 1):
            for name in (f"rank{rank}.jsonl", f"layers-rank{rank}.jsonl", f"gdn{layer}-rank{rank}.jsonl"):
                trace = Path("capture") / mode / name
                require((root / trace).read_bytes() == (reference / trace).read_bytes(),
                        f"{mode} trace changed with private capture: {name}")
    require(causal["ranks"] == old_causal["ranks"], "live causal boundary assessment changed")
    for rank in (0, 1):
        row = compare(root, rank, 12, layer=layer)
        require(row["native_different_words"] > 0, "capture no longer exhibits the split-convolution mismatch")
        row["captures"] = {
            mode: sha256((root / "capture" / mode / f"conv-rank{rank}-pos12.pt").read_bytes()).hexdigest()
            for mode in ("control", "mtp")
        }
        if layer in (4, 6):
            from assess_qwen38_holdout_recurrent import load

            load(root, verifier_ref, "mtp", rank, layer=layer)
            path = root / "capture" / "mtp" / f"rec12-mtp-rank{rank}.pt"
            row["verifier_recurrence_capture"] = sha256(path.read_bytes()).hexdigest()
        result.append(row)
    return {
        "run": root.name, "serial_reference": serial_ref.name, "verifier_reference": verifier_ref.name,
        "frozen_trace_exact": True, "restored_stream": causal["restored_stream"], "layer": layer,
        "scope": "CPU arithmetic models, not device SiLU instruction reproduction", "rows": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "serial_ref", "verifier_ref"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer", type=int, choices=(2, 4, 6), default=2)
    parser.add_argument("--shadow", type=Path)
    parser.add_argument("--paged-off", type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
