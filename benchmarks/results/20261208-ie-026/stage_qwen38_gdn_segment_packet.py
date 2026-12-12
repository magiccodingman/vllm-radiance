"""Capture both genuine verifier packets in the next two-layer GDN segment."""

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
        raise ValueError("fresh verifier root required")
    conv = tools / "qwen38-pos15-layer4-conv-contract.json"
    if (
        checksum(conv)
        != "93184f633fdd360b900ef4a99d5adf56f7b53e2814b7e38658fff54941790309"
    ):
        raise ValueError("prior source contract differs")
    passive("mtp", root, tools / "layer2-joint-contract.json")
    live(root, "mtp", json.loads(conv.read_bytes()))
    target = root / "target"
    b = target / "ie026_gdn_boundary.py"
    m = target / "radiance_gdn_observed.py"
    expected = tools.parent / "ie026-q38-l4-convlive-mtp-6e5bdc72/target"
    if any(checksum(p) != checksum(expected / p.name) for p in (b, m)):
        raise ValueError("original packet source mismatch")
    boundary = once(
        b.read_text(),
        '("1","2","4","5") if capture_only',
        '("1","2","4","5","6") if capture_only',
    )
    boundary = once(boundary, "if layer not in (2,4):", "if layer not in (2,4,5,6):")
    packet = once(
        m.read_text(), "hit[2] in (2,4) else None", "hit[2] in (2,4,5,6) else None"
    )
    mf = target / "inputs.sha256"
    paths = [Path(l.split("  ", 1)[1]) for l in mf.read_text().splitlines()]
    if not {m, b}.issubset(paths):
        raise ValueError("unsealed modules")
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    for p, v in ((m, packet), (b, boundary)):
        compile(v, str(p), "exec")
        p.write_text(v)
    mf.write_text("".join(f"{checksum(p)}  {p}\n" for p in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fresh", type=Path)
    p.add_argument("tools", type=Path)
    a = p.parse_args()
    print(stage(a.fresh, a.tools))
