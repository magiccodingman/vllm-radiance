"""Stage the shared passive layer-one pass on the frozen joint target and first verifier."""

import argparse
from pathlib import Path
import subprocess
from stage_qwen38_pos15_joint import stage as joint
from prepare_qwen38_position15_window import prepare, checksum
from stage_qwen38_pos15_raw import once


def stage(role, root):
    root = root.resolve()
    if role == "control":
        joint(root)
    else:
        prepare("mtp", root, first_on=True)
    t = root / "target"
    native = t / "ie026_native_layers.py"
    bound = t / "ie026_gdn_boundary.py"
    if (
        checksum(bound)
        != "114f17270a3019a74190eba032402723843a75804c49e46d359925f70a1d6142"
    ):
        raise ValueError("wrong GDN observer")
    n = native.read_text()
    n = once(
        n,
        "        with ExitStack() as stack:\n",
        f'        from ie026_gdn_boundary import observe_layer1\n        with ExitStack() as stack:\n            stack.enter_context(observe_layer1(modules,frame,"{role}"))\n',
    )
    native.write_text(n)
    b = bound.read_text()
    # Keep active() layer-zero-only for the numerical intervention. Redirect only readback helpers.
    if b.count("frame=active(prefix)") != 2 or b.count("frame = active(prefix)") != 1:
        raise ValueError("historical reader count changed")
    b = b.replace(
        "frame=active(prefix)", "frame=active(prefix) or layer1(prefix)"
    ).replace("frame = active(prefix)", "frame = active(prefix) or layer1(prefix)")
    b = once(
        b,
        "    left, weights, biases = [], [], []",
        '    if layer1(prefix) is not None:\n        focal, = frame["indices"]\n        frame["rows"]["conv_current"] = [[digest(mixed[focal])]]\n    left, weights, biases = [], [], []',
    )
    b += Path(__file__).with_name("qwen38_layer1_probe.py").read_text()
    bound.write_text(b)
    if role == "control":
        p = t / "qwen_gdn_linear_attn.py"
        s = p.read_text()
        s = once(
            s,
            "        if conv_active(self.prefix) is not None:\n            if num_actual_tokens != 1:",
            "        from ie026_gdn_boundary import layer1\n        if conv_active(self.prefix) is not None or layer1(self.prefix) is not None:\n            if num_actual_tokens != 1:",
        )
        s = once(
            s,
            "        if gdn_active(self.prefix) is not None:\n            q_width",
            "        if gdn_active(self.prefix) is not None or layer1(self.prefix) is not None:\n            q_width",
        )
    else:
        p = t / "radiance_gdn_observed.py"
        s = p.read_text()
        s = once(
            s,
            "        if conv_active(self.prefix) is not None:\n            if nseq != 1:",
            "        from ie026_gdn_boundary import layer1\n        if conv_active(self.prefix) is not None or layer1(self.prefix) is not None:\n            if nseq != 1:",
        )
    if role == "control":
        anchor = "        out_buf = core_attn_out[:num_actual_tokens].unsqueeze(1)\n        joint ="
        s = once(
            s,
            anchor,
            """        out_buf = core_attn_out[:num_actual_tokens].unsqueeze(1)
        if layer1(self.prefix) is not None:
            from ie026_native_trace import digest as layer1_digest
            slot1=int(non_spec_state_indices_tensor[0])
            if num_actual_tokens!=1 or not 0<slot1<len(ssm_state):
                raise ValueError("unexpected serial recurrence slot")
            layer1(self.prefix)["states"]["effective_entry"] = layer1_digest(ssm_state[slot1])
        joint =""",
        )
    else:
        start = s.index('        gdn_states(self.prefix,"r4d_verifier"')
        end = s.index("    # ---- chunked prefill", start)
        part = once(
            s[start:end],
            "        return True\n",
            """        if layer1(self.prefix) is not None:
            from ie026_native_trace import digest as layer1_digest
            own=tuple(int(i) for i in sidx[0].tolist())
            if nseq!=1 or T!=4 or tuple(cu.tolist())!=(0,4) or tuple(md.num_accepted_tokens.flatten().tolist())!=(1,) or len(own)!=4 or len(set(own))!=4 or not all(0<x<len(ssm_state) for x in own):
                raise ValueError("unbound second-row recurrent state")
            layer1(self.prefix)["states"]["effective_entry"] = layer1_digest(ssm_state[own[0]])
        return True
""",
        )
        s = s[:start] + part + s[end:]
    p.write_text(s)
    for f in (native, bound, p):
        compile(f.read_text(), str(f), "exec")
    mf = t / "inputs.sha256"
    paths = [Path(x.split("  ", 1)[1]) for x in mf.read_text().splitlines()]
    if not {native, bound, p}.issubset(paths):
        raise ValueError("unsealed passive probes")
    mf.write_text("".join(f"{checksum(k)}  {k}\n" for k in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("control", "mtp"))
    p.add_argument("root", type=Path)
    a = p.parse_args()
    print(stage(a.role, a.root))
