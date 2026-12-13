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


def stage(source, target, *, replay=False, layer=6, trace_control=None):
    if layer not in (6, 7, 8, 9, 10, 11, 12):
        raise ValueError("unsupported HC capture layer")
    if (target.parent != source.parent or any(target.iterdir())
            or not target.name.startswith(f"ie026-a12-layer{layer}-attention-hc-")):
        raise ValueError("layer-six HC trace needs fresh sibling scratch")
    if (source / "exit-status.txt").read_text().strip() != "0" or not (
        source / "restored-stream.json"
    ).stat().st_size:
        raise ValueError("layer-six boundary control did not restore")
    proof_name = "hc-assessment.json" if layer in (10, 11) else "assessment.json"
    proof = json.loads((source / proof_name).read_bytes())
    if proof["run"] != source.name or [rank["rank"] for rank in proof["ranks"]] != [0, 1]:
        raise ValueError("attention evidence does not own the source run")
    if layer in (10, 11) or (layer == 12 and replay):
        if (not replay or proof["wires_exact"] != 6 or any(
            len(rank["hc_waves"]) != 6 or any(
                wave["first_observed_difference"] != "combine-up"
                for wave in rank["hc_waves"][4:]
            ) for rank in proof["ranks"]
        )):
            raise ValueError("late-layer operand retention requires the verified combined trace")
    elif layer == 9:
        if proof["exact_probe_off_wires"] != 6 or proof["exact_decoder_traces"] != 2 or any(
            len(rank["waves"]) != 6 or any(
                wave["first_difference"] != "input" for wave in rank["waves"][4:]
            ) for rank in proof["ranks"]
        ):
            raise ValueError("layer-nine GDN input is not the authenticated open boundary")
        if replay:
            if trace_control is None or trace_control.parent != source.parent:
                raise ValueError("layer-nine operand capture requires a passive trace control")
            trace = json.loads((trace_control / "assessment.json").read_bytes())
            if ((trace_control / "exit-status.txt").read_text().strip() != "0"
                    or not (trace_control / "restored-stream.json").stat().st_size
                    or (trace["run"], trace["frozen"], trace["wires_exact"])
                    != (trace_control.name, source.name, 6)
                    or [rank["rank"] for rank in trace["ranks"]] != [0, 1]
                    or any(len(rank["hc_waves"]) != 6 or any(
                        wave["first_observed_difference"] != "combine-up"
                        for wave in rank["hc_waves"][4:]
                    ) for rank in trace["ranks"])):
                raise ValueError("layer-nine passive trace did not establish the HC-up boundary")
    elif layer == 7:
        if (len(proof["wire"]) != 2 or any(
            rank["native_weight_readbacks"] != 2 or len(rank["waves"]) != 2 or any(
                wave["final_changed_ranges_vs_live_solo"]
                or wave["first_complete_history_difference"] != "7:attention-input"
                for wave in rank["waves"]
            ) for rank in proof["ranks"]
        )):
            raise ValueError("layer-seven attention input is not the authenticated open boundary")
    elif layer in (8, 12):
        if (proof["mode"] != "candidate" or len(proof["wires"]) != 6 or any(
            rank["readbacks"] != 15 or len(rank["waves"]) != 6 or any(
                wave["changed_blocks_vs_solo"]["final-output"]
                or wave["first_remaining_decoder_sample"] != f"{layer}:attention-input"
                for wave in rank["waves"][4:]
            ) for rank in proof["ranks"]
        )):
            raise ValueError("layer-eight attention input is not the authenticated open boundary")
    elif (proof["wires_exact"] != 6 or any(
        wave["entry"] or not wave["attention-input"]
        for rank in proof["ranks"] for wave in rank["waves"][4:]
    )):
        raise ValueError("layer-six HC is not the authenticated open boundary")
    inputs = copy_sealed_inputs(source, target)
    model = Path("hooks/model.py")
    observer = Path("ie026_qwen4_prefill_boundary.py")
    if not {model, observer} <= set(inputs):
        raise ValueError("attention sources are outside the sealed inputs")
    if layer in (10, 11) or (layer == 12 and replay):
        expected = {
            10: "6d6b8fd4057b180b7848624306ee9c3db105eb162e6903137c8c84c239f5b675",
            12: "05fcb8deabc4c18115a8b6d56fb04aa10e757bf88167fc447fb97834c1b46754",
            11: "06a5caed8cced728b538b05501193036b875d28533b61f15cb67d43bdfaffde0",
        }[layer]
        if digest(target / observer) != expected:
            raise ValueError("late-layer capture observer differs from the verified source")
    elif layer == 12:
        rewrite(target / model, "04dccc8e6696e60c2f39d82de0016384d366dee6aede67c02dc92953f2b6c99a", (
            ("if self.layer_idx in (2, 3, 6, 7, 8, 9, 10, 11):",
             "if self.layer_idx in (2, 3, 6, 7, 8, 9, 10, 11, 12):"),
            ("mlp_history_positions=positions if self.layer_idx in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11) else None,",
             "mlp_history_positions=positions if self.layer_idx in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12) else None,"),
        ))
        rewrite(target / observer, "d9aa6af7e5e08729038125d4f9e8c295b7473dcd770c774bd68c2e1c921674e8", (
            ('layer not in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11) or site not in',
             'layer not in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12) or site not in'),
            ('    if layer in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11):\n        observe_attention_family("combine-"',
             '    if layer in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):\n        observe_attention_family("combine-"'),
            ('layer in (9, 10, 11) and (root / f"qsa-layer{layer}-boundary-history-enabled")',
             'layer in (9, 10, 11, 12) and (root / f"qsa-layer{layer}-boundary-history-enabled")'),
        ))
    elif layer == 9:
        rewrite(target / model, "84c0332c77f15755d6e05fd999de9b811391075b08bc36f631346fd84058b3bc", (
            ('        attn_hc = self.attn_hyper_connection\n        if self.layer_idx in (2, 3, 6, 7, 8):',
             '        attn_hc = self.attn_hyper_connection\n        if self.layer_idx in (2, 3, 6, 7, 8, 9):'),
            ('mlp_history_positions=positions if self.layer_idx in (2, 3, 4, 5, 6, 7, 8) else None,',
             'mlp_history_positions=positions if self.layer_idx in (2, 3, 4, 5, 6, 7, 8, 9) else None,'),
        ))
        rewrite(target / observer, "d572ddb1a20ff6746c112d851bb61dd46861caca5a72806946f281b52545bcaf", (
            ('layer not in (2, 3, 4, 5, 6, 7, 8) or site not in',
             'layer not in (2, 3, 4, 5, 6, 7, 8, 9) or site not in'),
            ('    if layer in (2, 3, 4, 5, 6, 7, 8):\n        observe_attention_family("combine-"',
             '    if layer in (2, 3, 4, 5, 6, 7, 8, 9):\n        observe_attention_family("combine-"'),
            ('or (layer == 8 and (root / "qsa-layer8-boundary-history-enabled").is_file())',
             'or (layer == 8 and (root / "qsa-layer8-boundary-history-enabled").is_file())\n'
             '        or (layer == 9 and (root / "qsa-layer9-boundary-history-enabled").is_file())'),
        ))
    elif layer == 8:
        rewrite(target / model, "86977c28eadfd70eeb8f57b9b5e59545814113b282636190e41561691dc06852", (
            ('        attn_hc = self.attn_hyper_connection\n        if self.layer_idx in (2, 3, 6, 7):',
             '        attn_hc = self.attn_hyper_connection\n        if self.layer_idx in (2, 3, 6, 7, 8):'),
            ('mlp_history_positions=positions if self.layer_idx in (2, 3, 4, 5, 6, 7) else None,',
             'mlp_history_positions=positions if self.layer_idx in (2, 3, 4, 5, 6, 7, 8) else None,'),
        ))
        rewrite(target / observer, "111b7b556f5b306e6156b3ff59f972847b5f46455014d523c2e0ff3d3cf9b484", (
            ('layer not in (2, 3, 4, 5, 6, 7) or site not in', 'layer not in (2, 3, 4, 5, 6, 7, 8) or site not in'),
            ('    if layer in (2, 3, 4, 5, 6, 7):\n        observe_attention_family("combine-"',
             '    if layer in (2, 3, 4, 5, 6, 7, 8):\n        observe_attention_family("combine-"'),
            ('        layer in (6, 7) and (root / "qsa-layer6-7-boundary-history-enabled").is_file()',
             '        (layer in (6, 7) and (root / "qsa-layer6-7-boundary-history-enabled").is_file())\n'
             '        or (layer == 8 and (root / "qsa-layer8-boundary-history-enabled").is_file())'),
        ))
    elif layer == 7:
        rewrite(target / model, "440e58b4db36d923a5ae463dfbd19252b67a23a1f358b1bf952e47ddd6266aaa", (
            ('        attn_hc = self.attn_hyper_connection\n        if self.layer_idx in (2, 3, 6):',
             '        attn_hc = self.attn_hyper_connection\n        if self.layer_idx in (2, 3, 6, 7):'),
            ('mlp_history_positions=positions if self.layer_idx in (2, 3, 4, 5, 6) else None,',
             'mlp_history_positions=positions if self.layer_idx in (2, 3, 4, 5, 6, 7) else None,'),
        ))
        rewrite(target / observer, "d219802eebfd16fb69dea04be4048a589c6a3f6c09bcead2789b733e2c16222d", (
            ('layer not in (2, 3, 4, 5, 6) or site not in', 'layer not in (2, 3, 4, 5, 6, 7) or site not in'),
            ('    if layer in (2, 3, 4, 5, 6):\n        observe_attention_family("combine-"',
             '    if layer in (2, 3, 4, 5, 6, 7):\n        observe_attention_family("combine-"'),
        ))
    else:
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
        elif replay or layer in (8, 9, 12):
            marker = 'touch "$r/observations/qsa-attention-family-enabled"\n'
            if code.count(marker) != 1:
                raise ValueError("ambiguous attention replay marker")
            extra = ""
            if replay:
                extra += f'touch "$r/observations/qsa-layer{layer}-attention-combine-replay-enabled"\n'
            if layer in (8, 9) or (layer == 12 and not replay):
                extra += f'touch "$r/observations/qsa-layer{layer}-boundary-history-enabled"\n'
            code = code.replace(marker, marker + extra)
        path.write_text(code)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--trace-control", type=Path)
    parser.add_argument("--layer", type=int, choices=(6, 7, 8, 9, 10, 11, 12), default=6)
    args = parser.parse_args()
    stage(args.source.resolve(strict=True), args.target.resolve(strict=True), replay=args.replay, layer=args.layer,
          trace_control=args.trace_control.resolve(strict=True) if args.trace_control else None)
