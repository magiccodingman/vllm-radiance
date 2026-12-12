"""Select the same compact position-15 verifier recurrence at two certified target sites."""

import argparse, json
from pathlib import Path
import subprocess
from stage_qwen38_family_live import stage as family
from stage_qwen38_pos15_raw import once
from prepare_qwen38_position15_window import checksum


def stage(root):
    root = root.resolve()
    family(root)
    model = root / "target/qwen_gdn_linear_attn.py"
    if (
        checksum(model)
        != "9da70a81ef48df2e01de89cea7a23ff7642cb311c9f9b27ffdcf4507947797b0"
    ):
        raise ValueError("historical candidate source changed")
    s = model.read_text()
    start = s.index("        joint = apply_pos15 and Path")
    end = s.index("        return\n", start)
    block = s[start:end]
    ref = json.loads(
        Path(__file__)
        .with_name("qwen38-layer1-recurrent-joint-contract.json")
        .read_text()
    )
    block = once(
        block,
        "        if apply_pos15:\n            recurrence_ref =",
        """        if family_apply:
            from ie026_native_trace import digest
            rank = owner
            joint = FamilyPath("/ie026-capture/gdn-recurrent-family").exists()
        if apply_pos15 or family_apply:
            recurrence_ref =""",
    )
    line = next(
        x for x in block.splitlines() if x.startswith("            recurrence_ref =")
    )
    block = once(block, line, line + f" if not family_apply else {ref!r}[rank]")
    block = once(
        block,
        "        if apply_pos15:\n            role=",
        "        if apply_pos15 or family_apply:\n            role=",
    )
    block = once(
        block,
        'frame["states"]["position15_recurrent"] = dict',
        'frame["states"]["position15_recurrent_layer1" if family_apply else "position15_recurrent"] = dict',
    )
    model.write_text(s[:start] + block + s[end:])
    bound = root / "target/ie026_gdn_boundary.py"
    s = bound.read_text()
    anchor = '    if Path("/ie026-capture/gdn-family-apply").exists(): path=path.with_suffix(".family.pt")'
    bound.write_text(
        once(
            s,
            anchor,
            anchor
            + '\n    if Path("/ie026-capture/gdn-recurrent-family").exists(): path=path.with_name(path.stem+".joint.pt")',
        )
    )
    gate = root / "gate/check_qwen38_pos15_target.py"
    s = gate.read_text()
    s = once(
        s,
        "    if observe.exists() or change.exists() or recurrent.exists() or family.exists():",
        '    extension = folder / "gdn-recurrent-family"\n    if observe.exists() or change.exists() or recurrent.exists() or family.exists() or extension.exists():',
    )
    s = once(
        s,
        '("before","stock","noop","joint","apply","apply","joint","noop","stock","after")',
        '("before","stock","noop","joint","conv1","apply","apply","conv1","joint","noop","stock","after")',
    )
    s = (
        s.replace(
            '("stock","noop","joint","apply")',
            '("stock","noop","joint","conv1","apply")',
        )
        .replace('("noop","joint","apply")', '("noop","joint","conv1","apply")')
        .replace('("joint","apply")', '("joint","conv1","apply")')
    )
    s = once(
        s,
        '                if arm == "apply": family.touch(exist_ok=False)',
        '                if arm in ("conv1","apply"): family.touch(exist_ok=False)\n                if arm == "apply": extension.touch(exist_ok=False)',
    )
    s = once(
        s,
        '                if arm == "apply": family.unlink()',
        '                if arm == "apply": extension.unlink()\n                if arm in ("conv1","apply"): family.unlink()',
    )
    s = once(
        s,
        '            if arm == "apply" and reference is None:',
        '            if arm == "conv1": expected = "0fc7c89e2bdfef88a9473d6384ebbc0601aad01291067e401df7b96d0c3c64f8"\n            if arm == "apply" and reference is None:',
    )
    gate.write_text(s)
    for p in (model, bound, gate):
        compile(p.read_text(), str(p), "exec")
    mf = root / "target/inputs.sha256"
    paths = [Path(x.split("  ", 1)[1]) for x in mf.read_text().splitlines()]
    if not {model, bound, gate}.issubset(paths):
        raise ValueError("unsealed files")
    mf.write_text("".join(f"{checksum(k)}  {k}\n" for k in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(stage(p.parse_args().root))
