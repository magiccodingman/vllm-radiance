"""Reuse pinned GDN history and packed QKVZ capture at the next matched boundary."""

import argparse
import json
from pathlib import Path

from stage_layer5_staged_candidate import copy_sealed_inputs, digest


def extend_observer(path):
    if digest(path) != "02941cdc370a0541c3ef165b8eb10cac07efa6f6e41aa31e44ca4dbdd9d0e1d4":
        raise ValueError("unexpected layer-six boundary observer")
    code = path.read_text()
    begin = '    if layer == 4 and (root / "qsa-layer4-gdn-qkvz-operands-enabled").is_file():'
    end = '    label = "mixed-gdn" if layer == 0 else f"layer{layer}-mixed-gdn"'
    if code.count(begin) != 1 or code.count(end) != 1:
        raise ValueError("layer-four QKVZ capture source differs")
    capture = code[code.index(begin):code.index(end)]
    capture = capture.replace("layer == 4", "layer == 6").replace("layer4", "layer6")
    for old, new in (
        (end, capture + end),
        ("_gdn_count = dict.fromkeys((0, 1, 2, 4, 5), 0)", "_gdn_count = dict.fromkeys((0, 1, 2, 4, 5, 6), 0)"),
        ("layer_gdn = layer in (1, 2, 4, 5)", "layer_gdn = layer in (1, 2, 4, 5, 6)"),
        ("_layer4_gdn_operand_case = 0", "_layer4_gdn_operand_case = 0\n_layer6_gdn_operand_case = 0"),
        ("global _layer2_gdn_operand_case, _layer4_gdn_operand_case",
         "global _layer2_gdn_operand_case, _layer4_gdn_operand_case, _layer6_gdn_operand_case"),
    ):
        if code.count(old) != 1:
            raise ValueError("ambiguous layer-six GDN anchor")
        code = code.replace(old, new)
    compile(code, str(path), "exec")
    path.write_text(code)


def extend_layer8_observer(path):
    from stage_layer6_attention_hc import rewrite

    code = path.read_text()
    begin = '    if layer == 6 and (root / "qsa-layer6-gdn-qkvz-operands-enabled").is_file():'
    end = '    label = "mixed-gdn" if layer == 0 else f"layer{layer}-mixed-gdn"'
    if code.count(begin) != 1 or code.count(end) != 1:
        raise ValueError("layer-six QKVZ capture source differs")
    capture = code[code.index(begin):code.index(end)].replace("layer == 6", "layer == 8").replace("layer6", "layer8")
    rewrite(path, "d9b313ee5d267698f5101aa9cbd0bcd3523b03bd69c6ae65d489b32c0592854f", (
        (end, capture + end),
        ("_gdn_count = dict.fromkeys((0, 1, 2, 4, 5, 6), 0)",
         "_gdn_count = dict.fromkeys((0, 1, 2, 4, 5, 6, 8), 0)"),
        ("layer_gdn = layer in (1, 2, 4, 5, 6)", "layer_gdn = layer in (1, 2, 4, 5, 6, 8)"),
        ("_layer6_gdn_operand_case = 0", "_layer6_gdn_operand_case = 0\n_layer8_gdn_operand_case = 0"),
        ("global _layer2_gdn_operand_case, _layer4_gdn_operand_case, _layer6_gdn_operand_case",
         "global _layer2_gdn_operand_case, _layer4_gdn_operand_case, _layer6_gdn_operand_case, _layer8_gdn_operand_case"),
    ))


def extend_layer9_observer(path):
    from stage_layer6_attention_hc import rewrite

    rewrite(path, "d53432e2f362f4c09d5ca3f1738562a8dd7e7a4d95ab3df7b6227a0b93e54653", (
        ("_gdn_count = dict.fromkeys((0, 1, 2, 4, 5, 6, 8), 0)",
         "_gdn_count = dict.fromkeys((0, 1, 2, 4, 5, 6, 8, 9), 0)"),
        ("layer_gdn = layer in (1, 2, 4, 5, 6, 8)",
         "layer_gdn = layer in (1, 2, 4, 5, 6, 8, 9)"),
    ))


def retain_late_qkvz(path, layer):
    from stage_layer6_attention_hc import rewrite

    code = path.read_text()
    begin = '    if layer == 8 and (root / "qsa-layer8-gdn-qkvz-operands-enabled").is_file():'
    end = '    label = "mixed-gdn" if layer == 0 else f"layer{layer}-mixed-gdn"'
    if code.count(begin) != 1 or code.count(end) != 1:
        raise ValueError("unexpected layer-eight QKVZ capture anchor")
    source_start = code.index(begin)
    source_stop = code.index(end)
    existing = '    if layer == 9 and (root / "qsa-layer9-gdn-qkvz-operands-enabled").is_file():'
    if layer in (10, 12):
        if code.count(existing) != 1 or not source_start < code.index(existing) < source_stop:
            raise ValueError("unexpected layer-nine QKVZ capture placement")
        source_stop = code.index(existing)
    capture = code[source_start:source_stop].replace("layer == 8", f"layer == {layer}").replace("layer8", f"layer{layer}")
    expected = {
        9: "02af55ba9e5a338b3ff0768ea83cc7cdcf25fc441a5f97c2ff0b3906e48a94ef",
        12: "3e4513a59a1a723945c1126925e2612f0228639a67caffc0038a45e4716644a7",
        10: "6d6b8fd4057b180b7848624306ee9c3db105eb162e6903137c8c84c239f5b675",
    }[layer]
    rewrite(path, expected, (
        (end, capture + end),
        ("_layer8_gdn_operand_case = 0", f"_layer8_gdn_operand_case = 0\n_layer{layer}_gdn_operand_case = 0"),
        ("global _layer2_gdn_operand_case, _layer4_gdn_operand_case, _layer6_gdn_operand_case, _layer8_gdn_operand_case",
         f"global _layer2_gdn_operand_case, _layer4_gdn_operand_case, _layer6_gdn_operand_case, _layer8_gdn_operand_case, _layer{layer}_gdn_operand_case"),
    ))


def extend_layer10_observers(boundary, model):
    from stage_layer6_attention_hc import rewrite

    rewrite(boundary, "c4a34df7c44351984cc4c3208be1f1c20051d3e0c67994ee1ebdb1ea54555ce2", (
        ("_gdn_count = dict.fromkeys((0, 1, 2, 4, 5, 6, 8, 9), 0)",
         "_gdn_count = dict.fromkeys((0, 1, 2, 4, 5, 6, 8, 9, 10), 0)"),
        ("layer_gdn = layer in (1, 2, 4, 5, 6, 8, 9)", "layer_gdn = layer in (1, 2, 4, 5, 6, 8, 9, 10)"),
        ('or (layer == 9 and (root / "qsa-layer9-boundary-history-enabled").is_file())',
         'or (layer in (9, 10) and (root / f"qsa-layer{layer}-boundary-history-enabled").is_file())'),
        ('layer not in (2, 3, 4, 5, 6, 7, 8, 9) or site not in',
         'layer not in (2, 3, 4, 5, 6, 7, 8, 9, 10) or site not in'),
        ('    if layer in (2, 3, 4, 5, 6, 7, 8, 9):\n        observe_attention_family("combine-"',
         '    if layer in (2, 3, 4, 5, 6, 7, 8, 9, 10):\n        observe_attention_family("combine-"'),
    ))
    rewrite(model, "b23903ab362b9bcf3e6d17da81de0d13f02c9fa02e7d0c9255e0f3b9c66fa02a", (
        ("if self.layer_idx in (2, 3, 6, 7, 8, 9):", "if self.layer_idx in (2, 3, 6, 7, 8, 9, 10):"),
        ("mlp_history_positions=positions if self.layer_idx in (2, 3, 4, 5, 6, 7, 8, 9) else None,",
         "mlp_history_positions=positions if self.layer_idx in (2, 3, 4, 5, 6, 7, 8, 9, 10) else None,"),
    ))


def stage(source, target, *, layer=6, retain_operands=False):
    if (target.parent != source.parent or any(target.iterdir())
            or not target.name.startswith(f"ie026-a12-layer{layer}-gdn-history-")):
        raise ValueError("GDN observer requires new sibling scratch")
    if (source / "exit-status.txt").read_text().strip() != "0" or not (
        source / "restored-stream.json"
    ).stat().st_size:
        raise ValueError("HC-up candidate did not restore")
    assessment = json.loads((source / "assessment.json").read_bytes())
    if retain_operands and layer != 12:
        raise ValueError("explicit operand retention requires layer twelve")
    if retain_operands:
        retain = True
        valid = (
            assessment["run"] == source.name
            and assessment["exact_probe_off_wires"] == 6
            and assessment["exact_decoder_traces"] == 2
            and [rank["rank"] for rank in assessment["ranks"]] == [0, 1]
            and all(len(rank["waves"]) == 6 and all(
                wave["first_difference"] == "qkvz" and wave["changes"]["input"] == 0
                and wave["changes"]["ba"] == 0 for wave in rank["waves"][4:]
            ) for rank in assessment["ranks"])
        )
    else:
        if (assessment["run"] != source.name or assessment["mode"] != "candidate"
                or [rank["rank"] for rank in assessment["ranks"]] != [0, 1]
                or len(assessment["wires"]) != 6):
            raise ValueError("GDN source is not a complete matched candidate")
        retain = layer in (9, 10) and assessment.get("site") == f"layer{layer}-attention"
        if retain:
            valid = all(
                len(rank["receipts"]) == 6 and all(
                    event["first_decoder_history_difference_vs_solo"] == f"{layer}:attention-output"
                    and event[f"layer{layer}_decoder_history_difference_vs_solo"][f"{layer}:attention-input"] == 0
                    and event["combine_output_changed_blocks_vs_solo"] == 0
                    for event in rank["receipts"][4:]
                ) for rank in assessment["ranks"]
            )
        elif layer in (9, 10):
            valid = all(
                rank["readbacks"] == (15 if layer == 10 else 10) and len(rank["waves"]) == 6 and all(
                    event["first_remaining_decoder_sample"] == f"{layer}:attention-output"
                    and not any(event["changed_blocks_vs_solo"].values())
                    for event in rank["waves"][4:]
                ) for rank in assessment["ranks"]
            )
        else:
            valid = assessment["site"] == f"layer{layer}-attention" and all(
                len(rank["receipts"]) == 6 and all(
                    event["first_decoder_history_difference_vs_solo"] == f"{layer}:attention-output"
                    for event in rank["receipts"][4:]
                ) for rank in assessment["ranks"]
            )
    if not valid:
        raise ValueError("GDN is not the authenticated open boundary")
    inputs = copy_sealed_inputs(source, target)
    observer = Path("ie026_qwen4_prefill_boundary.py")
    if observer not in inputs:
        raise ValueError("GDN trace observer is outside the sealed source")
    if retain:
        retain_late_qkvz(target / observer, layer)
    elif layer == 12:
        from stage_layer6_attention_hc import rewrite

        rewrite(target / observer, "05fcb8deabc4c18115a8b6d56fb04aa10e757bf88167fc447fb97834c1b46754", (
            ("_gdn_count = dict.fromkeys((0, 1, 2, 4, 5, 6, 8, 9, 10), 0)",
             "_gdn_count = dict.fromkeys((0, 1, 2, 4, 5, 6, 8, 9, 10, 12), 0)"),
            ("layer_gdn = layer in (1, 2, 4, 5, 6, 8, 9, 10)",
             "layer_gdn = layer in (1, 2, 4, 5, 6, 8, 9, 10, 12)"),
        ))
    elif layer == 10:
        model = Path("hooks/model.py")
        if model not in inputs:
            raise ValueError("layer-ten model hook is outside the sealed source")
        extend_layer10_observers(target / observer, target / model)
    else:
        extend = {
            6: extend_observer, 8: extend_layer8_observer, 9: extend_layer9_observer,
        }[layer]
        extend(target / observer)
    for name in ("run.sh", "target/compose.yml"):
        path = target / name
        code = path.read_text()
        if code.count(source.name + "-target") != 1:
            raise ValueError("ambiguous GDN experiment identity")
        code = code.replace(source.name + "-target", target.name + "-target")
        if name.endswith(".yml"):
            if code.count(str(source) + "/observations:/radiance-observer") != 1:
                raise ValueError("unexpected GDN observation mount")
            code = code.replace(str(source) + "/", str(target) + "/")
        elif retain:
            anchor = f'touch "$r/observations/qsa-layer{layer}-gdn-history-enabled"'
            if code.count(anchor) != 1:
                raise ValueError("ambiguous late-layer capture marker")
            line_end = code.index("\n", code.index(anchor))
            marker = f'\ntouch "$r/observations/qsa-layer{layer}-gdn-qkvz-operands-enabled"'
            code = code[:line_end] + marker + code[line_end:]
        elif layer == 12:
            anchor = 'touch "$r/observations/qsa-layer12-boundary-history-enabled"\n'
            if code.count(anchor) != 1:
                raise ValueError("ambiguous layer-twelve GDN activation")
            code = code.replace(anchor, anchor + 'touch "$r/observations/qsa-layer12-gdn-history-enabled"\n')
        elif layer == 10:
            anchor = 'touch "$r/observations/qsa-layer9-gdn-history-enabled"\n'
            if code.count(anchor) != 1:
                raise ValueError("ambiguous layer-ten capture anchor")
            code = code.replace(anchor, anchor + 'touch "$r/observations/qsa-layer10-gdn-history-enabled" '
                                '"$r/observations/qsa-layer10-boundary-history-enabled"\n')
        else:
            marker = "layer8-boundary-history" if layer in (8, 9) else "layer6-attention-history"
            anchor = f'touch "$r/observations/qsa-{marker}-enabled"\n'
            if code.count(anchor) != 1:
                raise ValueError("ambiguous GDN activation anchor")
            markers = f'"$r/observations/qsa-layer{layer}-gdn-history-enabled"'
            if layer != 9:
                markers += f' "$r/observations/qsa-layer{layer}-gdn-qkvz-operands-enabled"'
            code = code.replace(anchor, anchor + f"touch {markers}\n")
        path.write_text(code)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--layer", type=int, choices=(6, 8, 9, 10, 12), default=6)
    parser.add_argument("--retain-operands", action="store_true")
    args = parser.parse_args()
    stage(args.source.resolve(strict=True), args.target.resolve(strict=True), layer=args.layer,
          retain_operands=args.retain_operands)
