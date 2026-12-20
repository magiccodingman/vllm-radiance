"""Stage CPU-verified role bundles with unchanged guarded runners and post-row state capture."""

import argparse
from pathlib import Path
import subprocess
from stage_qwen38_pos15_target import stage as prepare_target
from stage_qwen38_pos15_raw import once
from prepare_qwen38_position15_window import prepare, checksum


def stage(mode, d, layer=0):
    if layer not in (0, 1, 2) or (layer == 2 and mode != "mtp"):
        raise ValueError("unqualified recurrence descriptor")
    d = d.resolve()
    if layer in (1, 2):
        if mode == "control":
            from stage_qwen38_family_live import stage as family

            family(d)
        else:
            from stage_qwen38_family_conv import stage as family

            family(mode, d)
    elif mode == "control":
        prepare_target(d)
    else:
        prepare("mtp", d, first_on=True)
    t = d / "target"
    boundary = t / "ie026_gdn_boundary.py"
    if checksum(boundary) != (
        "114f17270a3019a74190eba032402723843a75804c49e46d359925f70a1d6142"
        if layer == 0
        else {
            "control": "d4b52ac4463738fa980737adae7fb255a72a40e221597084f748478a34d06869",
            "mtp": "23c957e79d63bf6a00f7444348552fab44ab44749dbae5a21f678c898e1973ea",
        }[mode]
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
        if checksum(p) != (
            "4507fbac7e1d2add9e527a2dd32f46891617bd8d8f3dbab8c27de7bf34a70738"
            if layer == 0
            else "9da70a81ef48df2e01de89cea7a23ff7642cb311c9f9b27ffdcf4507947797b0"
        ):
            raise ValueError("unrecognized serial candidate")
        s = p.read_text()
        begin = s.index("        pos15 = (frame is not None")
        end = s.index("    def _forward_core_decode_spec_fused_norm", begin)
        body = s[begin:end]
        anchor = (
            "        if apply_pair:\n            from radiance_gdn import _gate_params"
            if not layer
            else '        joint = apply_pos15 and Path("/ie026-capture/pos15-recurrent-apply").exists()'
        )
        body = once(
            body,
            anchor,
            """        if apply_pos15:
            from ie026_gdn_boundary import save_recurrent15
            focal_slot = int(non_spec_state_indices_tensor[0])
            if not 0 < focal_slot < len(ssm_state) or tuple(ssm_state[focal_slot].shape) != (24,128,128):
                raise ValueError("wrong serial state geometry")
            focal_entry = ssm_state[focal_slot].detach().cpu().clone()
"""
            + anchor,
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
        if layer:
            body = once(
                body,
                "        if apply_pos15:\n            from ie026_gdn_boundary import save_recurrent15",
                "        if family_apply:\n            from ie026_gdn_boundary import save_recurrent15",
            )
            body = once(
                body,
                "        if apply_pos15:\n            save_recurrent15",
                "        if family_apply:\n            save_recurrent15",
            )
        p.write_text(s[:begin] + body + s[end:])
    else:
        p = t / "radiance_gdn_observed.py"
        if checksum(p) != (
            "6fb48b97da57a4418201f52819422444e732d24d63a7bc9f38a188bb660620d0"
            if layer == 0
            else "e3453be20b017a1c45ebaa3f6206aca5f8508c4f155326b791d0a0b9347cc9a1"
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
        if layer == 2:
            body = once(
                body,
                "        marked_frame=conv_active(self.prefix)",
                """        from ie026_gdn_boundary import family_site
        hit=family_site(self.prefix)
        marked_frame=hit[0] if hit is not None and hit[2]==2 else None""",
            )
            body = once(
                body,
                "            packet_entry=ssm_state[owned[0]].detach().cpu().clone()",
                """            from ie026_native_trace import digest as source_digest
            marked_frame["states"]["layer2_verifier_entry"]=dict(
                slot=owned[0], accepted=1, offset=1, packet=source_digest(ssm_state[owned[0]]),
                qkv=[source_digest(vv[1]) for vv in (q,k,v)], a=source_digest(a),b=source_digest(b))
            packet_entry=ssm_state[owned[0]].detach().cpu().clone()""",
            )
            body = once(
                body,
                '            save_recurrent15("mtp",vals,owned,fused)',
                """            observed_slots = checked_slots(sidx[:1],md.num_accepted_tokens,cu,len(ssm_state))
            if observed_slots!=owned:raise ValueError("verifier slot map moved during recurrence")
            marked_frame["states"]["layer2_verifier_exit"]=dict(
                slots=list(observed_slots),effective=source_digest(ssm_state[observed_slots[0]]),
                next=source_digest(ssm_state[observed_slots[1]]), core=source_digest(o[1]))
            save_recurrent15("mtp",vals,owned,fused)""",
            )
        elif layer:
            body = once(
                body,
                "marked_frame=conv_active(self.prefix)",
                "marked_frame=layer1(self.prefix)",
            )
            body = once(
                body,
                'marked_frame["positions"] == [14,15]',
                'marked_frame["positions"] == [15]',
            )
            body = once(
                body,
                'tuple(marked_frame["indices"])!=(0,1)',
                'tuple(marked_frame["indices"])!=(1,)',
            )
        p.write_text(s[:start] + body + s[end:])
    if layer:
        text = boundary.read_text()
        text = once(
            text,
            'f"rec15-{mode}-rank{rank}.pt"',
            f'f"rec15-layer{layer}-{{mode}}-rank{{rank}}.pt"',
        )
        text = once(
            text,
            "position=15,\n                slots=slots,",
            f"position=15, layer={layer},\n                slots=slots,",
        )
        if layer == 2:
            text = once(
                text,
                "def rows(prefix,site,*values):",
                """def rows(prefix,site,*values):
    if site=="core":
        hit=family_site(prefix)
        if hit is not None and hit[2]==2:
            if len(values)!=1:raise ValueError("wrong layer-two consumer arity")
            hit[0]["states"]["layer2_core_consumer"]=digest(values[0][hit[3]])""",
            )
        boundary.write_text(text)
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
    parser.add_argument("--layer", type=int, choices=(0, 1, 2), default=0)
    args = parser.parse_args()
    print(stage(args.mode, args.dest, args.layer))
