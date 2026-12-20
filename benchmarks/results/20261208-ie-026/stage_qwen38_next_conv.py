"""Reuse the native private row collector on two later GDN sites, keeping dispatch scope fixed."""

import argparse
from pathlib import Path
import subprocess
from stage_qwen38_next_probe import stage as prior
from stage_qwen38_pos15_raw import once
from prepare_qwen38_position15_window import checksum


def stage(role, root, contract):
    root = root.resolve()
    prior(role, root, contract)
    t = root / "target"
    boundary = t / "ie026_gdn_boundary.py"
    s = boundary.read_text()
    s = once(
        s, "def family_site(prefix):", "def family_site(prefix, *, capture_only=False):"
    )
    s = once(
        s,
        'or parts[-2] not in ("1", "2")',
        'or parts[-2] not in (("1","2","4","5") if capture_only else ("1","2"))',
    )
    s = once(
        s,
        '    idx = frame["indices"][frame["positions"].index(15)]\n    if idx != int(role == "mtp"):',
        '    if role=="control" and parts[-2] in ("4","5") and not Path("/ie026-capture/layer2-joint").exists(): return None\n    idx = frame["indices"][frame["positions"].index(15)]\n    if idx != int(role == "mtp"):',
    )
    if s.count("match = family_site(prefix)") != 2:
        raise ValueError("family reader drift")
    s = s.replace(
        "match = family_site(prefix)", "match = family_site(prefix,capture_only=True)"
    )
    near = '    if role == "control" and path.exists():'
    s = (
        once(
            s,
            near,
            '    if layer in (4,5): path=Path(f"/ie026-capture/conv-l{layer}-rank{rank}-pos15.pt")\n'
            + near,
        )
        if s.count(near) == 1
        else once(
            s,
            near + '\n        path = path.with_name(path.stem+".repeat.pt")',
            '    if layer in (4,5): path=Path(f"/ie026-capture/conv-l{layer}-rank{rank}-pos15.pt")\n'
            + near
            + '\n        path = path.with_name(path.stem+".repeat.pt")',
        )
    )
    boundary.write_text(s)
    model = t / (
        "qwen_gdn_linear_attn.py" if role == "control" else "radiance_gdn_observed.py"
    )
    s = model.read_text()
    anchor = "or family_site(self.prefix) is not None:"
    if s.count(anchor) != (2 if role == "control" else 1):
        raise ValueError("passive history or split gate drift")
    model.write_text(
        s.replace(anchor, "or family_site(self.prefix,capture_only=True) is not None:")
    )
    for p in (boundary, model):
        compile(p.read_text(), str(p), "exec")
    mf = t / "inputs.sha256"
    paths = [Path(x.split("  ", 1)[1]) for x in mf.read_text().splitlines()]
    if not {boundary, model}.issubset(paths):
        raise ValueError("unsealed source")
    mf.write_text("".join(f"{checksum(p)}  {p}\n" for p in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("control", "mtp"))
    p.add_argument("root", type=Path)
    p.add_argument("contract", type=Path)
    a = p.parse_args()
    print(stage(a.role, a.root, a.contract))
