"""Extend the frozen GDN observer to layer five without enabling interventions."""

import argparse
from hashlib import sha256
from pathlib import Path

SOURCE = "2ce8d30525e3da984c4f330118362494741acc9ee645a5cda5f105e5a62e66f1"
ANCHORS = (
    ("_gdn_count = dict.fromkeys((0, 1, 2, 4), 0)",
     "_gdn_count = dict.fromkeys((0, 1, 2, 4, 5), 0)"),
    ('layer_gdn = layer in (1, 2, 4) and (root / f"qsa-layer{layer}-gdn-history-enabled").is_file()',
     'layer_gdn = layer in (1, 2, 4, 5) and (root / f"qsa-layer{layer}-gdn-history-enabled").is_file()'),
)


def stage(source, *, retain_qkvz=False):
    if sha256(source).hexdigest() != SOURCE:
        raise ValueError("layer-five GDN observer requires the frozen boundary module")
    result = source.decode()
    for old, new in ANCHORS:
        if result.count(old) != 1:
            raise ValueError("layer-five GDN observer anchor is ambiguous")
        result = result.replace(old, new)
    if retain_qkvz:
        start = '    if layer == 4 and (root / "qsa-layer4-gdn-qkvz-operands-enabled").is_file():'
        stop = '    label = "mixed-gdn" if layer == 0 else f"layer{layer}-mixed-gdn"'
        declaration = "_layer4_gdn_operand_case = 0"
        scope = "    global _layer2_gdn_operand_case, _layer4_gdn_operand_case"
        if any(result.count(anchor) != 1 for anchor in (start, stop, declaration, scope)):
            raise ValueError("existing QKVZ operand capture anchors changed")
        block = result[result.index(start):result.index(stop)]
        block = (block.replace("layer == 4", "layer == 5").replace("layer4", "layer5")
                 .replace("layer-four", "layer-five"))
        result = result.replace(stop, block + stop)
        result = result.replace(declaration, declaration + "\n_layer5_gdn_operand_case = 0")
        result = result.replace(scope, scope + ", _layer5_gdn_operand_case")
    compile(result, "ie026_qwen4_prefill_boundary.py", "exec")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--retain-qkvz", action="store_true")
    args = parser.parse_args()
    result = stage(args.source.read_bytes(), retain_qkvz=args.retain_qkvz)
    with args.destination.open("x") as target:
        target.write(result)
