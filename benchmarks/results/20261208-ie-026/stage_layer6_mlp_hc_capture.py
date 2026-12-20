"""Capture layer-six MLP HyperConnection stages and replay operands."""

import argparse
import json
from pathlib import Path

from stage_layer5_staged_candidate import copy_sealed_inputs, digest
from stage_layer6_attention_hc import rewrite


def stage(source, target):
    if (target.parent != source.parent or any(target.iterdir())
            or not target.name.startswith("ie026-a12-layer6-mlp-hc-capture-")):
        raise ValueError("layer-six MLP capture requires fresh sibling scratch")
    if (source / "exit-status.txt").read_text().strip() != "0" or not (
        source / "restored-stream.json"
    ).stat().st_size:
        raise ValueError("boundary capture did not restore")
    proof = json.loads((source / "assessment.json").read_bytes())
    if (proof["run"] != source.name or proof["wires_exact"] != 6
            or [rank["rank"] for rank in proof["ranks"]] != [0, 1]
            or any(len(rank["waves"]) != 6 or any(w["first_difference"] != "6:mlp-input"
                                                    for w in rank["waves"][4:])
                   for rank in proof["ranks"])):
        raise ValueError("layer-six MLP input is not the authenticated open boundary")
    inputs = copy_sealed_inputs(source, target)
    model = Path("hooks/model.py")
    observer = Path("ie026_qwen4_prefill_boundary.py")
    if not {model, observer} <= set(inputs):
        raise ValueError("layer-six MLP capture sources are outside sealed inputs")
    rewrite(target / model, "4a609d9cf14c4065d4c471abe144751361bbdac8314bbc9914c66eb2b6910c1d", ((
        "mlp_history_positions=positions if self.layer_idx in (0, 1, 2, 3, 4, 5) else None,",
        "mlp_history_positions=positions if self.layer_idx in (0, 1, 2, 3, 4, 5, 6) else None,",
    ),))
    rewrite(target / observer, "9c734db88fabd91c0dae2adbe9d1a082cbbbc8b0a313a4e70b62ec1143f78b8d", ((
        '(layer in (3, 4, 5) and site == "mlp")', '(layer in (3, 4, 5, 6) and site == "mlp")',
    ),))
    for name in ("run.sh", "target/compose.yml"):
        path = target / name
        code = path.read_text()
        if code.count(source.name + "-target") != 1:
            raise ValueError("unexpected source MLP capture identity")
        code = code.replace(source.name + "-target", target.name + "-target")
        if name.endswith(".yml"):
            if code.count(str(source) + "/observations:/radiance-observer") != 1:
                raise ValueError("unexpected source MLP observation mount")
            code = code.replace(str(source) + "/", str(target) + "/")
        else:
            anchor = 'touch "$r/observations/qsa-layer6-attention-combine-replay-enabled"\n'
            if code.count(anchor) != 1:
                raise ValueError("unexpected source replay activation marker")
            code = code.replace(anchor, anchor
                                + 'touch "$r/observations/qsa-layer6-mlp-combine-replay-enabled"\n')
        path.write_text(code)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    stage(*(path.resolve(strict=True) for path in (args.source, args.target)))
