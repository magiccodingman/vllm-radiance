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


def stage_layer11(source, target):
    if (target.parent != source.parent or any(target.iterdir())
            or not target.name.startswith("ie026-a12-layer11-qsa-capture-")):
        raise ValueError("layer-eleven trace requires fresh sibling scratch")
    if ((source / "exit-status.txt").read_text().strip() != "0"
            or not (source / "restored-stream.json").stat().st_size):
        raise ValueError("layer-ten MoE candidate did not restore")
    proof = json.loads((source / "assessment.json").read_bytes())
    if ((proof["run"], proof["mode"]) != (source.name, "candidate")
            or [rank["rank"] for rank in proof["ranks"]] != [0, 1]
            or len(proof["wires"]) != 6
            or any(rank["readbacks"] != 10 or len(rank["waves"]) != 6 or any(
                wave["first_remaining_decoder_sample"] != "11:attention-output"
                or any(wave["changed_blocks_vs_solo"].values())
                for wave in rank["waves"][4:]
            ) for rank in proof["ranks"])):
        raise ValueError("layer-eleven attention is not the verified open boundary")
    inputs = copy_sealed_inputs(source, target)
    model = Path("hooks/model.py")
    qsa = Path("hooks/qsa-layer3.py")
    boundary = Path("ie026_qwen4_prefill_boundary.py")
    if not {model, qsa, boundary} <= set(inputs):
        raise ValueError("layer-eleven observer sources are outside the sealed inputs")
    rewrite(target / model, "f17d8e3afd3a4c16a1e8b0e07ce2a7ca55ec73d46feac00dfad39395928fcdbc", (
        ("if self.layer_idx in (2, 3, 6, 7, 8, 9, 10):", "if self.layer_idx in (2, 3, 6, 7, 8, 9, 10, 11):"),
        ("mlp_history_positions=positions if self.layer_idx in (2, 3, 4, 5, 6, 7, 8, 9, 10) else None,",
         "mlp_history_positions=positions if self.layer_idx in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11) else None,"),
    ))
    rewrite(target / qsa, "a08ff85732378bdd0e4c9d2ade99f1b521da2f52a5d293b61db25a0b9986035e", (
        ("for layer in (3, 7):", "for layer in (3, 7, 11):"),
    ))
    rewrite(target / boundary, "204a94f84f51dc667bb9ce5c1b0216cee4508c6f0f56188d1e1bd3fd953cc66a", (
        ('layer not in (2, 3, 4, 5, 6, 7, 8, 9, 10) or site not in',
         'layer not in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11) or site not in'),
        ('    if layer in (2, 3, 4, 5, 6, 7, 8, 9, 10):\n        observe_attention_family("combine-"',
         '    if layer in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11):\n        observe_attention_family("combine-"'),
        ('or (layer in (9, 10) and (root / f"qsa-layer{layer}-boundary-history-enabled").is_file())',
         'or (layer in (9, 10, 11) and (root / f"qsa-layer{layer}-boundary-history-enabled").is_file())'),
    ))
    for name in ("run.sh", "target/compose.yml"):
        path = target / name
        code = path.read_text()
        if code.count(source.name + "-target") != 1:
            raise ValueError("unexpected layer-eleven runner identity")
        code = code.replace(source.name + "-target", target.name + "-target")
        if name.endswith(".yml"):
            if code.count(str(source) + "/observations:/radiance-observer") != 1:
                raise ValueError("unexpected layer-eleven observation mount")
            code = code.replace(str(source) + "/", str(target) + "/")
        else:
            marker = 'touch "$r/observations/qsa-qsa-family-enabled"\n'
            if code.count(marker) != 1:
                raise ValueError("ambiguous layer-eleven trace activation")
            code = code.replace(marker, marker + 'touch "$r/observations/qsa-layer11-boundary-history-enabled"\n')
        path.write_text(code)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


def stage_layer11_packed(source, target):
    if (target.parent != source.parent or any(target.iterdir())
            or not target.name.startswith("ie026-a12-layer11-qkv-retention-")):
        raise ValueError("packed QKV capture requires fresh sibling scratch")
    if ((source / "exit-status.txt").read_text().strip() != "0"
            or not (source / "restored-stream.json").stat().st_size):
        raise ValueError("layer-eleven HC-up candidate did not restore")
    proof = json.loads((source / "assessment.json").read_bytes())
    if ((proof["run"], proof["mode"], proof["site"]) !=
            (source.name, "candidate", "layer11-attention")
            or [rank["rank"] for rank in proof["ranks"]] != [0, 1]
            or len(proof["wires"]) != 6
            or any(len(rank["receipts"]) != 6 or any(
                wave["layer11_qsa_changed_blocks_vs_solo"]["input"] != 0
                or wave["layer11_qsa_changed_blocks_vs_solo"]["raw-qkv"] == 0
                for wave in rank["receipts"][4:]
            ) for rank in proof["ranks"])):
        raise ValueError("packed QKV is not the authenticated open boundary")
    inputs = copy_sealed_inputs(source, target)
    qsa = Path("hooks/qsa-layer3.py")
    if qsa not in inputs:
        raise ValueError("QSA hook is outside the sealed inputs")
    anchor = '        observe_qsa("raw-qkv", qkv)\n'
    rewrite(target / qsa, "285fc59e2506ca3683dd1a18a6e36833d6dbcbe58fa54c1135ed5bb92100681f", (
        (anchor, anchor + '''        if ".layers.11." in self.layer_name:
            from ie026_qwen4_prefill_boundary import retain_layer3_qsa_replay
            retain_layer3_qsa_replay(hidden_states, qkv, self.qkv_proj.weight, positions, layer=11)
'''),
    ))
    for name in ("run.sh", "target/compose.yml"):
        path = target / name
        code = path.read_text()
        if code.count(source.name + "-target") != 1:
            raise ValueError("unexpected packed QKV runner identity")
        code = code.replace(source.name + "-target", target.name + "-target")
        if name.endswith(".yml"):
            if code.count(str(source) + "/observations:/radiance-observer") != 1:
                raise ValueError("unexpected packed QKV observation mount")
            code = code.replace(str(source) + "/", str(target) + "/")
        else:
            marker = 'touch "$r/observations/qsa-layer11-boundary-history-enabled"\n'
            if code.count(marker) != 1:
                raise ValueError("ambiguous packed QKV capture activation")
            code = code.replace(marker, marker + 'touch "$r/observations/qsa-layer11-packed-replay-enabled"\n')
        path.write_text(code)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--layer", type=int, choices=(7, 11), default=7)
    parser.add_argument("--packed", action="store_true")
    args = parser.parse_args()
    if args.packed and args.layer != 11:
        parser.error("--packed requires --layer 11")
    run = {7: stage, 11: stage_layer11_packed if args.packed else stage_layer11}[args.layer]
    run(*(path.resolve(strict=True) for path in (args.source, args.target)))
