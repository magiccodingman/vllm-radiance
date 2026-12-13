"""Stage the existing installed focal QKVZ route for a layer-five diagnostic."""

import argparse
from hashlib import sha256
from pathlib import Path
import re

from stage_layer5_gdn_history import stage as stage_boundary


GDN_SOURCE = "d79dea93421d33213cad77ca0311f465089d36b31ab2b1a7dfb31937d1a61ae6"
BEGIN = "def intervene_dense_layer4_qkvz("
END = "\n\ndef history_fingerprints("


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"ambiguous QKVZ anchor: {old!r}")
    return text.replace(old, new)


def stage(boundary_source, gdn_source):
    if sha256(gdn_source).hexdigest() != GDN_SOURCE:
        raise ValueError("layer-five QKVZ needs the frozen GDN source")
    boundary = stage_boundary(boundary_source)
    first = boundary.index(BEGIN)
    last = boundary.index(END, first)
    fn = boundary[first:last]
    fn = replace_once(fn, "layer != 4", "layer not in (4, 5)")
    fn = replace_once(fn, "    import torch\n", '''    mode = "candidate"
    if layer == 5:
        mode = (root / "qsa-layer5-gdn-qkvz-intervene-enabled").read_text().strip()
        if mode not in ("noop", "candidate"):
            raise ValueError("unknown layer-five QKVZ trial mode")
    import torch
''')
    fn = replace_once(fn, "    focal = operand[start:start + FOCAL_PROMPT_SPAN].contiguous()",
                      """    stock_focal = mix_digest(output[start:start + FOCAL_PROMPT_SPAN]) if mode == "noop" else None
    focal = operand[start:start + FOCAL_PROMPT_SPAN].contiguous()""")
    fn = replace_once(fn, "    output[start:start + FOCAL_PROMPT_SPAN].copy_(canonical)\n"
                      "    if (mix_digest(output[start:start + FOCAL_PROMPT_SPAN]) != expected\n",
                      '''    focal_expected = expected
    if mode == "candidate":
        output[start:start + FOCAL_PROMPT_SPAN].copy_(canonical)
    else:
        focal_expected = stock_focal
    if (mix_digest(output[start:start + FOCAL_PROMPT_SPAN]) != focal_expected
''')
    # Compare the no-op against its frozen full focal history after the calculation.
    fn = replace_once(fn, "    with (root / f\"layer{layer}-gdn-qkvz-intervention-rank-{rank}.jsonl\").open(\"a\") as out:",
                      '''    if mode == "noop" and history_fingerprints(output, start, FOCAL_PROMPT_SPAN) != authorized["stock_history"]:
        raise ValueError("layer-five QKVZ no-op changed stock")
    with (root / f"layer{layer}-gdn-qkvz-intervention-rank-{rank}.jsonl").open("a") as out:''')
    fn = replace_once(fn, "planned_workspace_bytes\": workspace}), file=out)",
                      '''planned_workspace_bytes": workspace,
                          **({"mode": mode, "focal_after": focal_expected} if layer == 5 else {})}), file=out)''')
    boundary = boundary[:first] + fn + boundary[last:]
    gdn = gdn_source.decode()
    old = r'if "\.layers\.4\." in "\." \+ self\.prefix:(\n +from ie026_qwen4_prefill_boundary import intervene_dense_layer4_qkvz)'
    gdn, count = re.subn(
        old, r'if any(f".layers.{layer}." in "." + self.prefix for layer in (4, 5)):\1', gdn
    )
    if count != 2:
        raise ValueError("unexpected GDN projection hook count")
    compile(boundary, "ie026_qwen4_prefill_boundary.py", "exec")
    compile(gdn, "qwen_gdn_linear_attn.py", "exec")
    return boundary, gdn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("boundary", "gdn", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    outputs = stage(args.boundary.read_bytes(), args.gdn.read_bytes())
    for name, text in zip(("ie026_qwen4_prefill_boundary.py", "gdn.py"), outputs, strict=True):
        with (args.destination / name).open("x") as path:
            path.write(text)
