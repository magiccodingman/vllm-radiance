"""Add a passive second GDN descriptor to the established position-15 observer."""

import argparse
from pathlib import Path
import subprocess
from stage_qwen38_layer2_joint import stage as target
from stage_qwen38_pos15_recurrent import stage as packet
from stage_qwen38_pos15_raw import once
from prepare_qwen38_position15_window import checksum


def stage(role, root, contract):
    root = root.resolve()
    if role == "control":
        target(root, contract)
    else:
        packet("mtp", root, 2)
    b = root / "target/ie026_gdn_boundary.py"
    n = root / "target/ie026_native_layers.py"
    s = b.read_text()
    s = once(
        s,
        'L1 = ContextVar("ie026_layer1", default=None)',
        'L1 = {i: ContextVar(f"ie026_gdn{i}",default=None) for i in (1,4)}',
    )
    s = once(
        s,
        '    return L1.get() if ".layers.1." in "." + prefix else None',
        '    parts=prefix.split(".")\n    if len(parts)<3 or parts[-3]!="layers" or parts[-2] not in ("1","4") or parts[-1]!="linear_attn": return None\n    return L1[int(parts[-2])].get()',
    )
    s = once(
        s,
        "def observe_layer1(modules, frame, role):",
        "def observe_layer1(modules, frame, role, layer_index=1):",
    )
    s = once(
        s,
        'role == "control" and not Path("/ie026-capture/pos15-recurrent-apply").exists()',
        'role == "control" and not Path("/ie026-capture/" + ("pos15-recurrent-apply" if layer_index==1 else "layer2-joint")).exists()',
    )
    s = once(s, "layer = modules[1]", "layer = modules[layer_index]")
    s = once(s, "token = L1.set(aux)", "token = L1[layer_index].set(aux)")
    s = once(s, "L1.reset(token)", "L1[layer_index].reset(token)")
    s = once(
        s,
        'f"/ie026-capture/layer1-rank{rank}.jsonl"',
        'f"/ie026-capture/layer{layer_index}-rank{rank}.jsonl"',
    )
    b.write_text(s)
    s = n.read_text()
    a = f'            stack.enter_context(observe_layer1(modules,frame,"{role}"))'
    n.write_text(
        once(
            s,
            a,
            a
            + f'\n            stack.enter_context(observe_layer1(modules,frame,"{role}",4))',
        )
    )
    for p in (n, b):
        compile(p.read_text(), str(p), "exec")
    mf = root / "target/inputs.sha256"
    paths = [Path(x.split("  ", 1)[1]) for x in mf.read_text().splitlines()]
    if not {n, b}.issubset(paths):
        raise ValueError("unsealed observers")
    mf.write_text("".join(f"{checksum(x)}  {x}\n" for x in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("control", "mtp"))
    p.add_argument("root", type=Path)
    p.add_argument("contract", type=Path)
    a = p.parse_args()
    print(stage(a.role, a.root, a.contract))
