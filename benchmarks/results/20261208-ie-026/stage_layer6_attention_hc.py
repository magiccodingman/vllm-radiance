"""Stage passive layer-six attention HyperConnection observations."""

import argparse
import json
from pathlib import Path

from stage_layer5_staged_candidate import copy_sealed_inputs, digest


def rewrite(path, expected, anchors):
    if digest(path) != expected:
        raise ValueError(f"sealed layer-six source changed: {path.name}")
    code = path.read_text()
    for original, replacement in anchors:
        if code.count(original) != 1:
            raise ValueError(f"ambiguous layer-six trace anchor: {path.name}")
        code = code.replace(original, replacement)
    compile(code, str(path), "exec")
    path.write_text(code)


def stage(source, target, *, replay=False):
    if (target.parent != source.parent or any(target.iterdir())
            or not target.name.startswith("ie026-a12-layer6-attention-hc-")):
        raise ValueError("layer-six HC trace needs fresh sibling scratch")
    if (source / "exit-status.txt").read_text().strip() != "0" or not (
        source / "restored-stream.json"
    ).stat().st_size:
        raise ValueError("layer-six boundary control did not restore")
    proof = json.loads((source / "assessment.json").read_bytes())
    if (proof["run"] != source.name or proof["wires_exact"] != 6
            or [rank["rank"] for rank in proof["ranks"]] != [0, 1]
            or any(wave["entry"] or not wave["attention-input"]
                   for rank in proof["ranks"] for wave in rank["waves"][4:])):
        raise ValueError("layer-six HC is not the authenticated open boundary")
    inputs = copy_sealed_inputs(source, target)
    model = Path("hooks/model.py")
    observer = Path("ie026_qwen4_prefill_boundary.py")
    if not {model, observer} <= set(inputs):
        raise ValueError("layer-six sources are outside the sealed inputs")
    rewrite(target / model, "ad9154a412d4ad89c6a3029539e97c27427979338a2243f37ea9c3fc54819c6e", (
        ('        attn_hc = self.attn_hyper_connection\n        if self.layer_idx in (2, 3):',
         '        attn_hc = self.attn_hyper_connection\n        if self.layer_idx in (2, 3, 6):'),
        ('mlp_history_positions=positions if self.layer_idx in (2, 3, 4, 5) else None,',
         'mlp_history_positions=positions if self.layer_idx in (2, 3, 4, 5, 6) else None,'),
    ))
    rewrite(target / observer, "db823a370dc407d30f14405674643265ec79b4ef4bfbf158cc677791e095f8a0", (
        ('layer not in (2, 3, 4, 5) or site not in', 'layer not in (2, 3, 4, 5, 6) or site not in'),
        ('    if layer in (2, 3, 4, 5):\n        observe_attention_family("combine-"',
         '    if layer in (2, 3, 4, 5, 6):\n        observe_attention_family("combine-"'),
    ))
    for name in ("run.sh", "target/compose.yml"):
        path = target / name
        code = path.read_text()
        if code.count(source.name + "-target") != 1:
            raise ValueError("unexpected source HC runner identity")
        code = code.replace(source.name + "-target", target.name + "-target")
        if name.endswith(".yml"):
            if code.count(str(source) + "/observations:/radiance-observer") != 1:
                raise ValueError("unexpected source HC observation mount")
            code = code.replace(str(source) + "/", str(target) + "/")
        elif replay:
            marker = 'touch "$r/observations/qsa-attention-family-enabled"\n'
            if code.count(marker) != 1:
                raise ValueError("ambiguous attention replay marker")
            code = code.replace(marker, marker
                                + 'touch "$r/observations/qsa-layer6-attention-combine-replay-enabled"\n')
        path.write_text(code)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    stage(args.source.resolve(strict=True), args.target.resolve(strict=True), replay=args.replay)
