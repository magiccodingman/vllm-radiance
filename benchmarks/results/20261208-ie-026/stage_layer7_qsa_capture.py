"""Observe layer-seven QSA internals and retain the original packed QKV witness."""

import argparse
import json
from pathlib import Path

from stage_layer5_staged_candidate import copy_sealed_inputs, digest
from stage_layer6_attention_hc import rewrite


def stage(source, target):
    if (target.parent != source.parent or any(target.iterdir())
            or not target.name.startswith("ie026-a12-layer7-qsa-capture-")):
        raise ValueError("QSA capture requires fresh sibling scratch")
    if (source / "exit-status.txt").read_text().strip() != "0" or not (
        source / "restored-stream.json"
    ).stat().st_size:
        raise ValueError("layer-seven attention candidate did not restore")
    proof = json.loads((source / "assessment.json").read_bytes())
    if ((proof["run"], proof["mode"], proof["site"]) != (source.name, "candidate", "layer7-attention")
            or [rank["rank"] for rank in proof["ranks"]] != [0, 1]
            or len(proof["wires"]) != 6
            or any(len(rank["receipts"]) != 6 or any(
                wave["first_decoder_history_difference_vs_solo"] != "7:attention-output"
                for wave in rank["receipts"][4:]
            ) for rank in proof["ranks"])):
        raise ValueError("layer-seven QSA is not the authenticated open boundary")
    inputs = copy_sealed_inputs(source, target)
    observer = Path("ie026_qwen4_prefill_boundary.py")
    qsa = Path("hooks/qsa-layer3.py")
    if not {observer, qsa} <= set(inputs):
        raise ValueError("QSA observer sources are outside the sealed inputs")
    rewrite(target / qsa, "b0e635ec042e443274335f1f6bd57b6b7ba8383504325b51ec3bda71a2118bdf", (
        ('''        def observe_qsa(stage, value):
            if ".layers.3." in self.layer_name:
                from ie026_qwen4_prefill_boundary import observe_attention_family
                observe_attention_family(stage, value, positions, layer=3, site="qsa")''',
         '''        def observe_qsa(stage, value):
            for layer in (3, 7):
                if f".layers.{layer}." in self.layer_name:
                    from ie026_qwen4_prefill_boundary import observe_attention_family
                    observe_attention_family(stage, value, positions, layer=layer, site="qsa")
                    break'''),
        ('''        observe_qsa("raw-qkv", qkv)
        if ".layers.3." in self.layer_name:''',
         '''        observe_qsa("raw-qkv", qkv)
        if ".layers.7." in self.layer_name:
            from ie026_qwen4_prefill_boundary import retain_layer3_qsa_replay
            retain_layer3_qsa_replay(hidden_states, qkv, self.qkv_proj.weight, positions, layer=7)
        if ".layers.3." in self.layer_name:'''),
    ))
    rewrite(target / observer, "18a5c4daac872028cbd72b52c9540612fd1764ef22005a463a2838590da88d0e", (
        ("def retain_layer3_qsa_replay(operand, output, weight, positions):",
         "def retain_layer3_qsa_replay(operand, output, weight, positions, *, layer=3):"),
        ('(root / "qsa-layer3-packed-replay-enabled")', '(root / f"qsa-layer{layer}-packed-replay-enabled")'),
        ('stem = f"layer3-qkv-rank{rank}-m{rows}"', 'stem = f"layer{layer}-qkv-rank{rank}-m{rows}"'),
    ))
    for name in ("run.sh", "target/compose.yml"):
        path = target / name
        code = path.read_text()
        if code.count(source.name + "-target") != 1:
            raise ValueError("unexpected QSA source runner identity")
        code = code.replace(source.name + "-target", target.name + "-target")
        if name.endswith(".yml"):
            if code.count(str(source) + "/observations:/radiance-observer") != 1:
                raise ValueError("unexpected QSA source observation mount")
            code = code.replace(str(source) + "/", str(target) + "/")
        else:
            anchor = 'touch "$r/observations/qsa-qsa-family-enabled"\n'
            if code.count(anchor) != 1:
                raise ValueError("ambiguous QSA observation activation")
            code = code.replace(anchor, anchor + 'touch "$r/observations/qsa-layer7-packed-replay-enabled"\n')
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
