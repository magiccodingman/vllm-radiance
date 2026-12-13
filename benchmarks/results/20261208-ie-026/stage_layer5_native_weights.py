"""Extend the successful shared-down arm with sealed consumed-weight replay."""

import argparse
import json
from pathlib import Path
import shutil

from stage_layer5_staged_candidate import copy_sealed_inputs, digest


PLAN_SHA = "f19430b58386ce9f7a22b3a3f9660e23ef7c4ebd1d4b6bf939bddcc8e46e14e2"


def stage(source, native, plan, target):
    if (target.parent != source.parent or native.parent != source.parent or any(target.iterdir())
            or not target.name.startswith("ie026-a12-layer5-native-weights-")):
        raise ValueError("native weight replay requires fresh sibling scratch")
    for run in (source, native):
        if (run / "exit-status.txt").read_text().strip() != "0" or not (
            run / "restored-stream.json"
        ).stat().st_size:
            raise ValueError("a prerequisite run did not restore")
    if plan.is_symlink() or plan.stat().st_mode & 0o077 or digest(plan) != PLAN_SHA:
        raise ValueError("native weight plan identity or custody changed")
    shared_proof = json.loads((source / "assessment.json").read_bytes())
    if (shared_proof["run"] != source.name or shared_proof["site"] != "shared-down_proj"
            or [r["readbacks"] for r in shared_proof["ranks"]] != [5, 5]):
        raise ValueError("shared-down-only control lacks exact readbacks")
    inputs = copy_sealed_inputs(source, target)
    history = Path("observations/layer5-native-router-history.json")
    history_sha = digest(native / history)
    if history_sha != json.loads(plan.read_bytes())["reference_sha256"]:
        raise ValueError("native router history is detached from the weight plan")
    shutil.copy2(native / history, target / history)
    private_plan = Path("observations/layer5-consumed-weight-plan.json")
    shutil.copy2(plan, target / private_plan)
    inputs.extend((history, private_plan))
    observer = Path("gate/native_layer2_routes.py")
    if observer not in inputs:
        raise ValueError("routing observer is outside the sealed inputs")
    (target / observer).write_bytes(Path(__file__).with_name(observer.name).read_bytes())
    for filename, anchor, extra in (
        ("run.sh", 'echo shared-down_proj > "$r/observations/qsa-layer5-moe-projection-intervene-enabled"\n',
         'touch "$r/observations/layer5-native-routes-enabled"\n'),
        ("target/compose.yml", "    environment:\n",
         f"      RADIANCE_LAYER5_ROUTE_SHA256: {history_sha}\n"
         f"      RADIANCE_LAYER5_WEIGHT_PLAN_SHA256: {PLAN_SHA}\n"),
    ):
        path = target / filename
        code = path.read_text()
        if code.count(source.name + "-target") != 1 or code.count(anchor) != 1:
            raise ValueError("ambiguous shared-down runner or activation")
        code = code.replace(source.name + "-target", target.name + "-target")
        if filename.endswith(".yml"):
            if code.count(str(source) + "/observations:/radiance-observer") != 1:
                raise ValueError("unexpected observation mount")
            code = code.replace(str(source) + "/", str(target) + "/")
        path.write_text(code.replace(anchor, anchor + extra))
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "native", "plan", "target"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    stage(*(path.resolve(strict=True) for path in (args.source, args.native, args.plan, args.target)))
