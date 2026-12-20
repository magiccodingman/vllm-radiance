"""Select the already-qualified compact recurrence at the now-authenticated third GDN site."""

import argparse, json
from pathlib import Path
import subprocess
from stage_qwen38_layer2_conv import stage as baseline
from stage_qwen38_pos15_raw import once
from prepare_qwen38_position15_window import checksum


def stage(root, contract):
    root = root.resolve()
    if (
        checksum(contract)
        != "eeebf5dd8a64fc44504ec86e3f735631818601603775bf2a1b15f9e305c509e5"
    ):
        raise ValueError("wrong bound layer-two state contract")
    baseline(root)
    t = root / "target"
    p = t / "qwen_gdn_linear_attn.py"
    s = p.read_text()
    if (
        checksum(p)
        != "2b9d42304aec7580acfb673ebc49ed46ca128cb40a367cff5c97700e10a1fc7d"
    ):
        raise ValueError("baseline model changed")
    start = s.index("        joint = apply_pos15 and Path")
    end = s.index("        return\n", start)
    part = s[start:end]
    part = once(
        part, "        if family_apply:\n", "        if family_apply or layer2_apply:\n"
    )
    part = once(
        part,
        '            joint = FamilyPath("/ie026-capture/gdn-recurrent-family").exists()',
        '            joint = FamilyPath("/ie026-capture/" + ("layer2-joint" if layer2_apply else "gdn-recurrent-family")).exists()',
    )
    if part.count("if apply_pos15 or family_apply:") != 2:
        raise ValueError("inherited custody scope drift")
    part = part.replace(
        "if apply_pos15 or family_apply:",
        "if apply_pos15 or family_apply or layer2_apply:",
    )
    ref = next(
        x for x in part.splitlines() if x.startswith("            recurrence_ref =")
    )
    part = once(
        part,
        ref,
        ref.replace(
            " = ",
            " = "
            + repr(json.loads(contract.read_bytes()))
            + "[rank] if layer2_apply else ",
            1,
        ),
    )
    part = once(
        part,
        '["position15_recurrent_layer1" if family_apply',
        '["position15_recurrent_layer2" if layer2_apply else "position15_recurrent_layer1" if family_apply',
    )
    part = once(
        part,
        '["layer2_serial_recurrent"] =',
        '["layer2_joint_recurrent" if joint else "layer2_serial_recurrent"] =',
    )
    p.write_text(s[:start] + part + s[end:])
    b = t / "ie026_gdn_boundary.py"
    s = b.read_text()
    for anchor in (
        '    if Path("/ie026-capture/layer2-conv").exists(): path=path.with_name(path.stem+".layer2.pt")',
        '    path = root / f"rec15-layer2-{mode}-rank{rank}.pt"',
    ):
        s = once(
            s,
            anchor,
            anchor
            + '\n    if Path("/ie026-capture/layer2-joint").exists(): path=path.with_name(path.stem+".r4d.pt")',
        )
    # Keep both role-specific names on repeated recurrence captures.
    s = once(
        s,
        '        path = path.with_suffix(".repeat.pt")',
        '        path = path.with_name(path.stem+".repeat.pt")',
    )
    b.write_text(s)
    g = root / "gate/check_qwen38_pos15_target.py"
    s = g.read_text()
    s = once(
        s,
        "    if layer2.exists():",
        '    joint2=folder/"layer2-joint"\n    if joint2.exists():raise ValueError("stale joint sentinel")\n    if layer2.exists():',
    )
    s = once(
        s,
        '"pair","apply","apply","pair"',
        '"pair","conv2","apply","apply","conv2","pair"',
    )
    s = s.replace('"pair","apply")', '"pair","conv2","apply")')
    s = once(
        s,
        'if arm == "apply": layer2.touch(exist_ok=False)',
        'if arm in ("conv2","apply"): layer2.touch(exist_ok=False)\n                if arm == "apply": joint2.touch(exist_ok=False)',
    )
    s = once(
        s,
        'if arm == "apply": layer2.unlink()',
        'if arm == "apply": joint2.unlink()\n                if arm in ("conv2","apply"): layer2.unlink()',
    )
    s = once(
        s,
        '            if arm == "apply" and reference is None:',
        '            if arm == "conv2": expected="3657a195f5f9c21c3d5f1ac7112f5150fc2e01285af643177a23b32d03d05d2d"\n            if arm == "apply" and reference is None:',
    )
    g.write_text(s)
    for x in (p, b, g):
        compile(x.read_text(), str(x), "exec")
    mf = t / "inputs.sha256"
    paths = [Path(x.split("  ", 1)[1]) for x in mf.read_text().splitlines()]
    assert {p, b, g}.issubset(paths)
    mf.write_text("".join(f"{checksum(x)}  {x}\n" for x in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("contract", type=Path)
    args = parser.parse_args()
    print(stage(args.root, args.contract))
