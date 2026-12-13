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


def stage(source, target):
    if (target.parent != source.parent or any(target.iterdir())
            or not target.name.startswith("ie026-a12-layer6-gdn-history-")):
        raise ValueError("GDN observer requires new sibling scratch")
    if (source / "exit-status.txt").read_text().strip() != "0" or not (
        source / "restored-stream.json"
    ).stat().st_size:
        raise ValueError("HC-up candidate did not restore")
    assessment = json.loads((source / "assessment.json").read_bytes())
    if (assessment["run"] != source.name or assessment["mode"] != "candidate"
            or assessment["site"] != "layer6-attention"
            or [rank["rank"] for rank in assessment["ranks"]] != [0, 1]
            or any(len(rank["receipts"]) != 6 or any(
                event["first_decoder_history_difference_vs_solo"] != "6:attention-output"
                for event in rank["receipts"][4:]
            ) for rank in assessment["ranks"])):
        raise ValueError("layer-six GDN is not the authenticated open boundary")
    inputs = copy_sealed_inputs(source, target)
    observer = Path("ie026_qwen4_prefill_boundary.py")
    if observer not in inputs:
        raise ValueError("GDN trace observer is outside the sealed source")
    extend_observer(target / observer)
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
        else:
            anchor = 'touch "$r/observations/qsa-layer6-attention-history-enabled"\n'
            if code.count(anchor) != 1:
                raise ValueError("ambiguous GDN activation anchor")
            code = code.replace(anchor, anchor + 'touch "$r/observations/qsa-layer6-gdn-history-enabled" '
                                '"$r/observations/qsa-layer6-gdn-qkvz-operands-enabled"\n')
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
