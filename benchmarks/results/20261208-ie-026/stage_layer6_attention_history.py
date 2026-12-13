"""Collect complete layer-six attention histories after verified layer-five replay."""

import argparse
import json
from pathlib import Path

from stage_layer5_staged_candidate import copy_sealed_inputs, digest


def stage(source, target):
    if (target.parent != source.parent or any(target.iterdir())
            or not target.name.startswith("ie026-a12-layer6-attention-history-")):
        raise ValueError("attention history requires fresh sibling scratch")
    if (source / "exit-status.txt").read_text().strip() != "0" or not (
        source / "restored-stream.json"
    ).stat().st_size:
        raise ValueError("source endpoint restoration is incomplete")
    proof = json.loads((source / "assessment.json").read_bytes())
    if (proof["run"] != source.name or [rank["native_weight_readbacks"] for rank in proof["ranks"]] != [2, 2]
            or any(wave["final_changed_ranges_vs_live_solo"] for rank in proof["ranks"] for wave in rank["waves"])):
        raise ValueError("layer-five full history has not cleared")
    inputs = copy_sealed_inputs(source, target)
    observer = Path("ie026_qwen4_prefill_boundary.py")
    path = target / observer
    if observer not in inputs or digest(path) != "611fc5ec46d7a525a51743352ff2a21a665d1c20b9b2b0276073d53887b6ac3f":
        raise ValueError("unexpected sealed boundary observer")
    anchor = '    if mixed and (handoff or (layer_gdn and stage in ("attention-input", "attention-output"))):'
    code = path.read_text()
    if code.count(anchor) != 1:
        raise ValueError("ambiguous full-history observer anchor")
    code = code.replace(anchor, '''    layer6_attention = (
        layer == 6 and stage in ("entry", "attention-input", "attention-output")
        and (root / "qsa-layer6-attention-history-enabled").is_file()
    )
    if mixed and (handoff or layer6_attention
                  or (layer_gdn and stage in ("attention-input", "attention-output"))):''')
    compile(code, str(path), "exec")
    path.write_text(code)
    for filename in ("run.sh", "target/compose.yml"):
        path = target / filename
        code = path.read_text()
        if code.count(source.name + "-target") != 1:
            raise ValueError("unexpected source runner identity")
        code = code.replace(source.name + "-target", target.name + "-target")
        if filename.endswith(".yml"):
            if code.count(str(source) + "/observations:/radiance-observer") != 1:
                raise ValueError("unexpected source observation mount")
            code = code.replace(str(source) + "/", str(target) + "/")
        else:
            marker = 'touch "$r/observations/layer5-native-routes-enabled"\n'
            if code.count(marker) != 1:
                raise ValueError("ambiguous activation marker")
            code = code.replace(marker, marker + 'touch "$r/observations/qsa-layer6-attention-history-enabled"\n')
        path.write_text(code)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    stage(args.source.resolve(strict=True), args.target.resolve(strict=True))
