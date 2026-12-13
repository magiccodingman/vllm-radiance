"""Extend the successful shared-down arm with sealed consumed-weight replay."""

import argparse
import json
from pathlib import Path
import shutil

from stage_layer5_staged_candidate import copy_sealed_inputs, digest


PLAN_SHA = "f19430b58386ce9f7a22b3a3f9660e23ef7c4ebd1d4b6bf939bddcc8e46e14e2"


def stage(source, native, plan, target, *, layer=5):
    expected_plan = {
        5: PLAN_SHA,
        6: "d96493e688b9b58ae6dc3f4424bdeb5ffffd12cbb7b49aac133e5334ee9d0e7e",
    }[layer]
    if (target.parent != source.parent or native.parent != source.parent or any(target.iterdir())
            or not target.name.startswith(f"ie026-a12-layer{layer}-native-weights-")):
        raise ValueError("native weight replay requires fresh sibling scratch")
    for run in (source, native):
        if (run / "exit-status.txt").read_text().strip() != "0" or not (
            run / "restored-stream.json"
        ).stat().st_size:
            raise ValueError("a prerequisite run did not restore")
    if plan.is_symlink() or plan.stat().st_mode & 0o077 or digest(plan) != expected_plan:
        raise ValueError("native weight plan identity or custody changed")
    shared_proof = json.loads((source / "assessment.json").read_bytes())
    if (shared_proof["run"] != source.name or shared_proof["site"] != "shared-down_proj"
            or [r["readbacks"] for r in shared_proof["ranks"]] != [5, 5]):
        raise ValueError("shared-down-only control lacks exact readbacks")
    if layer == 6 and any(
        w["final_changed_ranges_vs_live_solo"] != [[1984, 2048]]
        for rank in shared_proof["ranks"] for w in rank["waves"]
    ):
        raise ValueError("remaining MoE differences do not match the sealed routed row")
    inputs = copy_sealed_inputs(source, target)
    history = Path(f"observations/layer{layer}-native-router-history.json")
    history_sha = digest(native / history)
    if history_sha != json.loads(plan.read_bytes())["reference_sha256"]:
        raise ValueError("native router history is detached from the weight plan")
    if layer == 5:
        shutil.copy2(native / history, target / history)
        inputs.append(history)
    elif history not in inputs or digest(target / history) != history_sha:
        raise ValueError("layer-six shared-down source lacks its sealed routing history")
    private_plan = Path(f"observations/layer{layer}-consumed-weight-plan.json")
    shutil.copy2(plan, target / private_plan)
    inputs.append(private_plan)
    observer = Path("gate/native_layer2_routes.py")
    if observer not in inputs:
        raise ValueError("routing observer is outside the sealed inputs")
    (target / observer).write_bytes(Path(__file__).with_name(observer.name).read_bytes())
    edits = [
        ("run.sh", 'echo shared-down_proj > "$r/observations/qsa-layer5-moe-projection-intervene-enabled"\n',
         'touch "$r/observations/layer5-native-routes-enabled"\n'),
        ("target/compose.yml", "    environment:\n",
         f"      RADIANCE_LAYER5_ROUTE_SHA256: {history_sha}\n"
         f"      RADIANCE_LAYER5_WEIGHT_PLAN_SHA256: {expected_plan}\n"),
    ] if layer == 5 else [
        ("run.sh", 'touch "$r/observations/layer6-native-routes-enabled"\n', ""),
        ("target/compose.yml", "    environment:\n",
         f"      RADIANCE_LAYER6_WEIGHT_PLAN_SHA256: {expected_plan}\n"),
    ]
    for filename, anchor, extra in edits:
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
    parser.add_argument("--layer", type=int, choices=(5, 6), default=5)
    args = parser.parse_args()
    stage(*(path.resolve(strict=True) for path in (args.source, args.native, args.plan, args.target)),
          layer=args.layer)
