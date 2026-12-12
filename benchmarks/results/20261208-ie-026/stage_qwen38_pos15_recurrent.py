"""Stage CPU-verified role bundles with unchanged guarded runners and post-row state capture."""

import argparse
from pathlib import Path
import subprocess
from stage_qwen38_pos15_target import stage as prepare_target
from stage_qwen38_pos15_raw import once
from prepare_qwen38_position15_window import prepare, checksum


def stage(mode, d):
    d = d.resolve()
    if mode == "control":
        prepare_target(d)
    else:
        prepare("mtp", d, first_on=True)
    t = d / "target"
    boundary = t / "ie026_gdn_boundary.py"
    if (
        checksum(boundary)
        != "114f17270a3019a74190eba032402723843a75804c49e46d359925f70a1d6142"
    ):
        raise ValueError("unrecognized capture module")
    existing = Path(__file__).with_name("qwen38_recurrent_capture.py").read_text()
    snapshot = existing[existing.index("def snapshot(") : existing.index("def before(")]
    boundary.write_text(
        boundary.read_text()
        + "\n"
        + snapshot
        + "\n"
        + once(
            Path(__file__).with_name("qwen38_pos15_recurrent_capture.py").read_text(),
            "from qwen38_recurrent_capture import snapshot\n",
            "",
        )
    )
    if mode == "control":
        p = t / "qwen_gdn_linear_attn.py"
        if (
            checksum(p)
            != "4507fbac7e1d2add9e527a2dd32f46891617bd8d8f3dbab8c27de7bf34a70738"
        ):
            raise ValueError("unrecognized serial candidate")
        s = p.read_text()
        begin = s.index("        pos15 = (frame is not None")
        end = s.index("    def _forward_core_decode_spec_fused_norm", begin)
        body = s[begin:end]
        body = once(
            body,
            "        if apply_pair:\n            from radiance_gdn import _gate_params",
            """        if apply_pos15:
            from ie026_gdn_boundary import save_recurrent15
            focal_slot = int(non_spec_state_indices_tensor[0])
            if not 0 < focal_slot < len(ssm_state) or tuple(ssm_state[focal_slot].shape) != (24,128,128):
                raise ValueError("wrong serial state geometry")
            focal_entry = ssm_state[focal_slot].detach().cpu().clone()
        if apply_pair:
            from radiance_gdn import _gate_params""",
        )
        body = once(
            body,
            "        return\n",
            """        if apply_pos15:
            save_recurrent15("control",dict(packed=mixed_qkv_non_spec, a=a, b=b, A_log=self.A_log,
                             dt_bias=self.dt_bias, entry_state=focal_entry,
                             native_output=out_buf.reshape(-1,128),next_state=ssm_state[focal_slot]),(focal_slot,))
        return
""",
        )
        p.write_text(s[:begin] + body + s[end:])
    else:
        p = t / "radiance_gdn_observed.py"
        if (
            checksum(p)
            != "6fb48b97da57a4418201f52819422444e732d24d63a7bc9f38a188bb660620d0"
        ):
            raise ValueError("unrecognized verifier")
        s = p.read_text()
        start = s.index('        gdn_states(self.prefix,"r4d_verifier"')
        end = s.index("    # ---- chunked prefill", start)
        body = s[start:end]
        body = once(
            body,
            "        if (zg is not None",
            """        marked_frame=conv_active(self.prefix)
        focal_packet=marked_frame is not None and marked_frame["positions"] == [14,15]
        if focal_packet:
            from ie026_gdn_boundary import save_recurrent15,checked_slots
            if T!=4 or nseq!=1 or tuple(marked_frame["indices"])!=(0,1) or tuple(ssm_state.shape[1:]) != (24,128,128):
                raise ValueError("unexpected live verifier frame")
            owned=checked_slots(sidx[:1],md.num_accepted_tokens,cu,len(ssm_state))
            packet_entry=ssm_state[owned[0]].detach().cpu().clone()
        did_fuse=False
        if (zg is not None""",
        )
        body = once(
            body,
            "        return True\n",
            """        if focal_packet:
            vals=dict(q=q,k=k,v=v,a=a,b=b,A_log=A_log,dt_bias=dt_bias,
                      packet_entry=packet_entry,entry_state=ssm_state[owned[0]],
                      next_state=ssm_state[owned[1]],native_output=o)
            fused = did_fuse
            if fused:
                if zg is None or nrm is None: raise ValueError("unbound fused gate")
                vals.update(z_gate=zg[:T],norm_weight=nrm[0],norm_eps=torch.tensor(nrm[1],dtype=torch.float64),norm_activation=torch.tensor(nrm[2],dtype=torch.int32))
            save_recurrent15("mtp",vals,owned,fused)
        return True
""",
        )
        body = once(
            body,
            "            self._radiance_normed = True",
            "            did_fuse=True\n            self._radiance_normed = True",
        )
        p.write_text(s[:start] + body + s[end:])
    for path in (boundary, p):
        compile(path.read_text(), str(path), "exec")
    manifest = t / "inputs.sha256"
    paths = [Path(x.split("  ", 1)[1]) for x in manifest.read_text().splitlines()]
    if not {boundary, p}.issubset(paths):
        raise ValueError("unsealed captures")
    manifest.write_text("".join(f"{checksum(path)}  {path}\n" for path in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", manifest], check=True)
    return checksum(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("control", "mtp"))
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    print(stage(args.mode, args.dest))
