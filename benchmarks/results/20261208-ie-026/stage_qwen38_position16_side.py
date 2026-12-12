"""Stage separate diagnostic streams on a fresh copy of the exact qualified position-15 worker."""

import argparse
from pathlib import Path
import shutil
import subprocess
from prepare_qwen38_position15_window import checksum
from stage_qwen38_pos15_raw import once

PREV = {
    "control": (
        "ie026-q38-gdn-final-campaign-UY74aI7w-target",
        "84a28ba61af695c9f9225ce86868cfae84990e9fffac3e9b3f95194a97c816a7",
    ),
    "mtp": (
        "ie026-q38-gdn-final-packet-t8Nm4F3b",
        "a9351daf7e76a1f5de6064fb4eee1309316d551a1071d3b102ec56d39b744105",
    ),
}


def stage(root, role):
    root = root.resolve()
    base = root.parent / PREV[role][0]
    mf = base / "target/inputs.sha256"
    if root.exists() or checksum(mf) != PREV[role][1]:
        raise ValueError("source manifest or destination")
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    root.mkdir(mode=0o700)
    for folder in ("target", "gate"):
        shutil.copytree(
            base / folder, root / folder, ignore=shutil.ignore_patterns("__pycache__")
        )
    for name in (
        ("run.sh", "stream.py", "generated.py")
        if role == "mtp"
        else ("run.sh", "stream.py")
    ):
        shutil.copy2(base / name, root / name)
    (root / "capture" / role).mkdir(parents=True, mode=0o700)
    t = root / "target"
    b = t / "ie026_gdn_boundary.py"
    n = t / "ie026_native_layers.py"
    model = t / (
        "qwen_gdn_linear_attn.py" if role == "control" else "radiance_gdn_observed.py"
    )
    s = once(
        b.read_text(),
        "def rows(prefix,site,*values):",
        "def rows(prefix,site,*values):\n    rows16(prefix,site,values)",
    )
    s = once(
        s,
        "    family_history(prefix, storage, mixed, weight, bias, slot, accepted, start, stop)",
        "    history16(prefix,storage,mixed,weight,bias,slot,accepted,start,stop)\n    family_history(prefix, storage, mixed, weight, bias, slot, accepted, start, stop)",
    )
    b.write_text(
        s + "\n" + Path(__file__).with_name("qwen38_position16_side.py").read_text()
    )
    s = (
        n.read_text()
        + f"""
_original_observe16=observe

@contextmanager
def observe(runner,scheduler_output,positions,selected,inputs_embeds):
    from ie026_gdn_boundary import observe16
    with observe16(runner,scheduler_output,positions,selected,inputs_embeds,{role!r}):
        with _original_observe16(runner,scheduler_output,positions,selected,inputs_embeds):
            yield
"""
    )
    n.write_text(s)
    s = model.read_text()
    if role == "control":
        s = once(
            s,
            'gdn_states(self.prefix,"native_serial",conv_state,ssm_state,non_spec_state_indices_tensor,None)',
            'from ie026_gdn_boundary import focal16,state16\n        state16(self.prefix,ssm_state,non_spec_state_indices_tensor[:1],"pre")\n        gdn_states(self.prefix,"native_serial",conv_state,ssm_state,non_spec_state_indices_tensor,None)',
        )
        anchor = "or family_site(self.prefix,capture_only=True) is not None:"
        if s.count(anchor) != 2:
            raise ValueError("side scope drift")
        s = s.replace(
            anchor,
            "or family_site(self.prefix,capture_only=True) is not None or focal16(self.prefix) is not None:",
        )
        start = s.index(
            '        if layer2_apply or layer4_apply:\n            frame["states"]'
        )
        s = s[:start] + once(
            s[start:],
            "(slot2,),layer=layer)\n        return",
            '(slot2,),layer=layer)\n        state16(self.prefix,ssm_state,non_spec_state_indices_tensor[:1],"post")\n        return',
        )
    else:
        anchor = '            save_recurrent15("mtp",vals,owned,fused,layer=hit[2])\n        return True'
        s = once(
            s,
            anchor,
            anchor.replace(
                "        return True",
                '        from ie026_gdn_boundary import state16\n        state16(self.prefix,ssm_state,sidx[:1],"post")\n        return True',
            ),
        )
    model.write_text(s)
    for x in (model, b, n):
        compile(x.read_text(), str(x), "exec")
    paths = []
    for line in mf.read_text().splitlines():
        _, name = line.split("  ", 1)
        p = Path(name)
        paths.append(root / p.relative_to(base) if p.is_relative_to(base) else p)
    if not {model, b, n}.issubset(paths):
        raise ValueError("unsealed scope")
    mf = t / "inputs.sha256"
    mf.write_text("".join(f"{checksum(p)}  {p}\n" for p in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fresh", type=Path)
    p.add_argument("role", choices=PREV)
    a = p.parse_args()
    print(stage(a.fresh, a.role))
