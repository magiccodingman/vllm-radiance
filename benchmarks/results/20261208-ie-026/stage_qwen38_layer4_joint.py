"""Reuse the position-15 scratch recurrence with layer-four live and packet contracts."""

import argparse
import json
import subprocess
from pathlib import Path

from prepare_qwen38_position15_window import checksum
from stage_qwen38_later_family_live import stage as live
from stage_qwen38_next_conv import stage as passive
from stage_qwen38_pos15_raw import once


def stage(root, tools):
    root = root.resolve()
    if root.exists():
        raise ValueError("new destination required")
    conv = tools / "qwen38-pos15-layer4-conv-contract.json"
    rec = tools / "qwen38-pos15-layer4-recurrence-contract.json"
    if (
        checksum(conv)
        != "93184f633fdd360b900ef4a99d5adf56f7b53e2814b7e38658fff54941790309"
        or checksum(rec)
        != "e98d62cc033916b12daeccd88a80ed66176689c57a9136d4580d440cade19ea6"
    ):
        raise ValueError("recorded convolution or recurrence contract differs")
    passive("control", root, tools / "layer2-joint-contract.json")
    live(root, "control", json.loads(conv.read_bytes()))
    t = root / "target"
    model = t / "qwen_gdn_linear_attn.py"
    if (
        checksum(model)
        != "5d312e58b9b8e088f953179147ecd7877279c52b967102f5a30e510cdb0db433"
    ):
        raise ValueError("wrong convolution-only predecessor")
    src = model.read_text()
    start = src.index("        joint = apply_pos15 and Path")
    end = src.index("        return\n", start)
    fragment = src[start:end]
    fragment = once(
        fragment,
        "        if family_apply or layer2_apply:\n",
        "        if family_apply or layer2_apply or layer4_apply:\n",
    )
    fragment = once(
        fragment,
        '("layer2-joint" if layer2_apply else "gdn-recurrent-family")',
        '("layer2-joint" if layer2_apply or layer4_apply else "gdn-recurrent-family")',
    )
    anchor = "        if apply_pos15 or family_apply or layer2_apply:"
    if fragment.count(anchor) != 2:
        raise ValueError("precondition or postcondition drift")
    fragment = fragment.replace(
        anchor, anchor.replace("layer2_apply:", "layer2_apply or layer4_apply:")
    )
    fragment = once(
        fragment,
        "            recurrence_ref = ",
        f"            recurrence_ref = {json.loads(rec.read_bytes())!r}[rank] if layer4_apply else ",
    )
    fragment = once(
        fragment,
        '["position15_recurrent_layer2" if layer2_apply',
        '["position15_recurrent_layer4" if layer4_apply else "position15_recurrent_layer2" if layer2_apply',
    )
    fragment = once(
        fragment,
        '"layer4_serial_recurrent" if layer4_apply',
        '"layer4_joint_recurrent" if layer4_apply',
    )
    src = src[:start] + fragment + src[end:]
    compile(src, str(model), "exec")
    mf = t / "inputs.sha256"
    paths = [Path(l.split("  ", 1)[1]) for l in mf.read_text().splitlines()]
    if model not in paths:
        raise ValueError("model missing from source manifest")
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    model.write_text(src)
    mf.write_text("".join(f"{checksum(p)}  {p}\n" for p in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fresh", type=Path)
    p.add_argument("tools", type=Path)
    a = p.parse_args()
    print(stage(a.fresh, a.tools))
