"""Extend a fresh layer-four passive bundle for the two-repeat convolution-only trial."""

import argparse
import json
import subprocess
from pathlib import Path
from stage_qwen38_pos15_raw import once
from prepare_qwen38_position15_window import checksum


def patch_target(s, refs):
    start = s.index("        family_apply = False")
    end = s.index("        if pos15:", start)
    fragment = s[start:end]
    fragment = once(
        fragment,
        "        family_info = family_site(self.prefix)",
        """        from pathlib import Path as FamilyPath
        layer4_apply=False
        family_info=family_site(self.prefix)
        if layer==4 and frame is not None and frame["positions"]==[15] and FamilyPath("/ie026-capture/layer2-joint").is_file():
            family_info=family_site(self.prefix,capture_only=True)
            if family_info is None or family_info[1:]!=("control",4,0): raise ValueError("unbound layer-four focal row")
            layer4_apply=True""",
    )
    fragment = once(
        fragment,
        '            tref=refs[f"control-{owner}-{layer}"]',
        "            if layer4_apply: refs.update("
        + repr(refs)
        + ')\n            tref=refs[f"control-{owner}-{layer}"]',
    )
    fragment = once(
        fragment,
        "            if layer==1 and not (target_match and verifier_match):",
        "            if (layer==1 or layer4_apply) and not (target_match and verifier_match):",
    )
    fragment = fragment.replace(
        "family_apply or layer2_apply", "family_apply or layer2_apply or layer4_apply"
    )
    s = s[:start] + fragment + s[end:]
    pre = s.index(
        "        if layer2_apply:\n            from ie026_gdn_boundary import save_recurrent15",
        start,
    )
    s = s[:pre] + s[pre:].replace(
        "        if layer2_apply:", "        if layer2_apply or layer4_apply:", 1
    )
    j = s.index(
        '        if layer2_apply:\n            frame["states"]["layer2_joint_recurrent"',
        pre,
    )
    e = s.index("        return\n", j)
    rec = (
        s[j:e]
        .replace("if layer2_apply:", "if layer2_apply or layer4_apply:")
        .replace(
            '["layer2_joint_recurrent" if joint',
            '["layer4_serial_recurrent" if layer4_apply else "layer2_joint_recurrent" if joint',
        )
        .replace("(slot2,))", "(slot2,),layer=layer)")
    )
    return s[:j] + rec + s[e:]


def patch_packet(s):
    s = once(
        s,
        "hit=family_site(self.prefix)",
        "hit=family_site(self.prefix,capture_only=True)",
    )
    s = once(s, "hit[2]==2 else None", "hit[2] in (2,4) else None")
    for phase in ("entry", "exit"):
        s = once(
            s, f'["layer2_verifier_{phase}"]', f'[f"layer{{hit[2]}}_verifier_{phase}"]'
        )
    return once(
        s,
        'save_recurrent15("mtp",vals,owned,fused)',
        'save_recurrent15("mtp",vals,owned,fused,layer=hit[2])',
    )


def stage(root, role, refs):
    t = root / "target"
    m = t / (
        "qwen_gdn_linear_attn.py" if role == "control" else "radiance_gdn_observed.py"
    )
    b = t / "ie026_gdn_boundary.py"
    mf = t / "inputs.sha256"
    paths = [Path(l.split("  ", 1)[1]) for l in mf.read_text().splitlines()]
    if not {b, m}.issubset(paths) or any(not p.is_relative_to(root) for p in (b, m)):
        raise ValueError("wrong fresh sealed bundle")
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    out = (
        patch_target(m.read_text(), refs)
        if role == "control"
        else patch_packet(m.read_text())
    )
    src = b.read_text()
    src = once(
        src,
        "def save_recurrent15(mode, values, slots, gated=False):",
        'def save_recurrent15(mode, values, slots, gated=False, *, layer=2):\n    if layer not in (2,4): raise ValueError("unexpected recurrence descriptor")',
    )
    src = once(src, 'f"rec15-layer2-{mode}', 'f"rec15-layer{layer}-{mode}')
    src = once(src, "layer=2,", "layer=layer,")
    compile(out, str(m), "exec")
    compile(src, str(b), "exec")
    m.write_text(out)
    b.write_text(src)
    mf.write_text("".join(f"{checksum(p)}  {p}\n" for p in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fresh", type=Path)
    p.add_argument("role", choices=["control", "mtp"])
    p.add_argument("refs", type=Path)
    a = p.parse_args()
    root = a.fresh.resolve()
    if (
        (root / "pid").exists()
        or (root / "control.json").exists()
        or (root / "mtp.json").exists()
    ):
        raise SystemExit("fresh staged bundle required")
    if checksum(a.refs) != "93184f633fdd360b900ef4a99d5adf56f7b53e2814b7e38658fff54941790309":
        raise ValueError("layer-four evidence contract drift")
    print(stage(root, a.role, json.loads(a.refs.read_text())))
