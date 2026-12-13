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


def stage(source):
    if sha256(source).hexdigest() != SOURCE:
        raise ValueError("layer-five GDN observer requires the frozen boundary module")
    result = source.decode()
    for old, new in ANCHORS:
        if result.count(old) != 1:
            raise ValueError("layer-five GDN observer anchor is ambiguous")
        result = result.replace(old, new)
    compile(result, "ie026_qwen4_prefill_boundary.py", "exec")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    result = stage(args.source.read_bytes())
    with args.destination.open("x") as target:
        target.write(result)
