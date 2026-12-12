"""Produce a fresh passive derivative of each frozen post-position16 worker."""

import argparse, shutil, subprocess
from pathlib import Path
from prepare_qwen38_position15_window import checksum
from stage_qwen38_pos15_raw import once

BASE = {
    "control": (
        "ie026-q38-p16-family-campaign-KCHiDy28-target",
        "b004c54cbdf8604dddf6870cb2cafec2c2423d5fce14cab935f2aaecac9c8edc",
    ),
    "mtp": (
        "ie026-q38-p16-mtp-Qp2hB9jL",
        "9bb993a83ab1a35fcb08cc03bfa03eaec68ea53bc45c6d2c8dabcc0cb4633d6a",
    ),
}


def stage(role, root):
    root = root.resolve()
    source = root.parent / BASE[role][0]
    mf = source / "target/inputs.sha256"
    if root.exists() or checksum(mf) != BASE[role][1]:
        raise ValueError("fresh destination or frozen source")
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    root.mkdir(mode=0o700)
    for folder in ("target", "gate"):
        shutil.copytree(
            source / folder, root / folder, ignore=shutil.ignore_patterns("__pycache__")
        )
    for name in (
        ("run.sh", "stream.py", "generated.py")
        if role == "mtp"
        else ("run.sh", "stream.py")
    ):
        shutil.copy2(source / name, root / name)
    (root / "capture" / role).mkdir(parents=True, mode=0o700)
    t = root / "target"
    b = t / "ie026_gdn_boundary.py"
    m = t / (
        "qwen_gdn_linear_attn.py" if role == "control" else "radiance_gdn_observed.py"
    )
    n = t / "ie026_native_layers.py"
    bs = once(
        b.read_text(),
        "def rows(prefix,site,*values):",
        "def rows(prefix,site,*values):\n    roll_rows(prefix,site,values)",
    )
    bs = once(
        bs,
        "    history16(prefix,storage,mixed,weight,bias,slot,accepted,start,stop)",
        "    roll_history(prefix,storage,mixed,weight,bias,slot,accepted,start,stop)\n    history16(prefix,storage,mixed,weight,bias,slot,accepted,start,stop)",
    )
    bs += "\n" + Path(__file__).with_name("qwen38_packet_rollover.py").read_text()
    model = m.read_text()
    if role == "control":
        model = once(
            model,
            "from ie026_gdn_boundary import focal16,state16",
            "from ie026_gdn_boundary import focal16,state16,roll0,roll_state",
        )
        for phase in ("pre", "post"):
            old = f'        state16(self.prefix,ssm_state,non_spec_state_indices_tensor[:1],"{phase}")'
            model = once(
                model,
                old,
                old
                + f'\n        roll_state(self.prefix,ssm_state,non_spec_state_indices_tensor[:1],1,[0,1],"{phase}")',
            )
        anchor = "or focal16(self.prefix) is not None:"
        if model.count(anchor) != 2:
            raise ValueError("serial observer scope drift")
        model = model.replace(
            anchor,
            "or focal16(self.prefix) is not None or roll0(self.prefix) is not None:",
        )
    else:
        a = '        gdn_states(self.prefix,"r4d_verifier",conv_state,ssm_state,sidx[:nseq],md.num_accepted_tokens)'
        model = once(
            model,
            a,
            '        from ie026_gdn_boundary import roll0,roll_state\n        if roll0(self.prefix) is not None: roll_state(self.prefix,ssm_state,sidx[:nseq],int(md.num_accepted_tokens[0]),cu.tolist(),"pre")\n'
            + a,
        )
        anchor = "or family_site(self.prefix,capture_only=True) is not None:"
        model = once(
            model,
            anchor,
            "or family_site(self.prefix,capture_only=True) is not None or roll0(self.prefix) is not None:",
        )
        a = '        state16(self.prefix,ssm_state,sidx[:1],"post")'
        model = once(
            model,
            a,
            '        if roll0(self.prefix) is not None: roll_state(self.prefix,ssm_state,sidx[:nseq],int(md.num_accepted_tokens[0]),cu.tolist(),"post")\n'
            + a,
        )
    ns = (
        n.read_text()
        + f"""
_original_rollover_observe=observe

@contextmanager
def observe(runner,scheduler_output,positions,selected,inputs_embeds):
    from ie026_gdn_boundary import observe_roll
    with observe_roll(runner,scheduler_output,positions,selected,inputs_embeds,{role!r}):
        with _original_rollover_observe(runner,scheduler_output,positions,selected,inputs_embeds):
            yield
"""
    )
    for p, src in ((b, bs), (m, model), (n, ns)):
        compile(src, str(p), "exec")
        p.write_text(src)
    paths = []
    for ln in mf.read_text().splitlines():
        _, p = ln.split("  ", 1)
        p = Path(p)
        paths.append(root / p.relative_to(source) if p.is_relative_to(source) else p)
    if not {b, m, n}.issubset(paths):
        raise ValueError("unsealed side sources")
    mf = t / "inputs.sha256"
    mf.write_text("".join(f"{checksum(p)}  {p}\n" for p in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=BASE)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    print(stage(a.role, a.root))
