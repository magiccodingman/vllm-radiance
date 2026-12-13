"""Prepare read-only native route capture from the authenticated stock MoE run."""

import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import read_lines
from dense_layer2_moe_capture import ROWS
from stage_layer5_staged_candidate import copy_sealed_inputs, digest


OBSERVER = "9dc9df5175dbc6077253467d5d383dbd192262e4466784d37677f45f834536ea"


def stage(source, target):
    if (target.parent != source.parent or any(target.iterdir())
            or not target.name.startswith("ie026-a12-layer5-native-routes-")):
        raise ValueError("native route capture requires fresh sibling scratch")
    if ((source / "exit-status.txt").read_text().strip() != "0"
            or not (source / "restored-stream.json").stat().st_size):
        raise ValueError("stock MoE capture did not restore")
    proof = json.loads((source / "moe-assessment.json").read_bytes())
    if (proof["capture"] != source.name or proof["exact_wires"] != 6
            or proof["exact_decoder_traces"] != 2 or [item["rank"] for item in proof["ranks"]] != [0, 1]):
        raise ValueError("stock MoE capture evidence is incomplete")
    inputs = copy_sealed_inputs(source, target)
    observer = target / "gate/native_layer2_routes.py"
    if digest(observer) != OBSERVER:
        raise ValueError("loaded native route observer source changed")
    observer.write_bytes(Path(__file__).with_name(observer.name).read_bytes())
    history = []
    for rank in (0, 1):
        rows = [item for item in read_lines(source, f"layer5-moe-rank-{rank}.jsonl") if item["stage"] == "router"]
        if (tuple(item["rows"] for item in rows) != ROWS or
                any(item["rank"] != rank or item["row_shape"] != [256] for item in rows)):
            raise ValueError("native router logit history ownership changed")
        history.append([{"rank": rank, "wave": wave, "rows": item["rows"], "history": item["history"]}
                        for wave, item in enumerate(rows)])
    certificate = Path("observations/layer5-native-router-history.json")
    (target / certificate).write_text(json.dumps({"ranks": history}))
    inputs.append(certificate)
    for filename in ("run.sh", "target/compose.yml"):
        path = target / filename
        code = path.read_text()
        if code.count(source.name + "-target") != 1:
            raise ValueError("unexpected stock MoE container identity")
        code = code.replace(source.name, target.name)
        if filename == "run.sh":
            anchor = 'touch "$r/observations/qsa-layer5-moe-operands-enabled"\n'
            extra = 'touch "$r/observations/layer5-native-routes-enabled"\n'
        else:
            anchor = "    environment:\n"
            extra = f"      RADIANCE_LAYER5_ROUTE_SHA256: {digest(target / certificate)}\n"
        if code.count(anchor) != 1:
            raise ValueError("ambiguous layer-five native route activation anchor")
        path.write_text(code.replace(anchor, anchor + extra))
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    stage(args.source.resolve(strict=True), args.target.resolve(strict=True))
