"""Prepare a fresh, sealed layer-five MLP HC-up serving arm."""

import argparse
import json
from pathlib import Path

from stage_layer5_staged_candidate import copy_sealed_inputs, digest
from stage_layer5_staged_live import stage as stage_hook


def stage(reference, target, proof):
    if (target.parent != reference.parent or any(target.iterdir())
            or not target.name.startswith("ie026-a12-layer5-mlp-noop-")):
        raise ValueError("layer-five MLP no-op requires fresh sibling scratch")
    if ((reference / "exit-status.txt").read_text().strip() != "0"
            or not (reference / "restored-stream.json").stat().st_size):
        raise ValueError("MLP capture did not restore cleanly")
    receipt = json.loads(proof.read_bytes())
    if (receipt["capture"]["run"] != reference.name or receipt["capture"]["site"] != "layer5-mlp"
            or receipt["restoration"]["exit_status"] != 0
            or [arm["rank"] for arm in receipt["ranks"]] != [0, 1]):
        raise ValueError("MLP replay proof does not match the capture")
    for arm in receipt["ranks"]:
        screen = arm["screen"]
        if (not screen["matched_focal_output_exact"] or not screen["exact_sample_and_invariance_passed"]
                or {item["rows"] for item in screen["comparisons"]} != {2164, 2292}
                or any(item["exact_word_mismatches"] or item["held_out_mismatches"]
                       for item in screen["comparisons"])):
            raise ValueError("MLP exact comparator did not pass")
    inputs = copy_sealed_inputs(reference, target)
    manifest = Path("observations/layer5-mlp-staged-reference.json")
    (target / manifest).write_bytes(proof.read_bytes())
    inputs.append(manifest)
    hook = target / "hooks/layer5-staged-combine.py"
    hook.write_text(stage_hook(hook.read_bytes(), mlp=True))
    helper = Path(__file__).with_name("layer5_staged_live.py")
    (target / helper.name).write_bytes(helper.read_bytes())
    for relative in ("target/compose.yml", "run.sh"):
        path = target / relative
        source = path.read_text()
        if source.count(reference.name + "-target") != 1:
            raise ValueError("ambiguous source serving target")
        source = source.replace(reference.name, target.name)
        if relative == "target/compose.yml":
            anchor = "      RADIANCE_DIAGNOSTIC_LAYER5_STAGED: candidate\n"
            if source.count(anchor) != 1:
                raise ValueError("missing existing layer-five attention mode")
            source = source.replace(anchor, anchor + "      RADIANCE_DIAGNOSTIC_LAYER5_MLP_STAGED: noop\n"
                                    f"      RADIANCE_DIAGNOSTIC_LAYER5_MLP_REFERENCE: {digest(proof)}\n")
        path.write_text(source)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "target", "proof"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    stage(args.reference.resolve(strict=True), args.target.resolve(strict=True), args.proof)
