"""Stage the bounded one-row recurrence after the verified position-15 convolution."""

import argparse, json
from pathlib import Path
import subprocess
from stage_qwen38_pos15_target import stage as prepare
from stage_qwen38_pos15_raw import once
from prepare_qwen38_position15_window import checksum


def stage(root):
    root = root.resolve()
    prepare(root)
    p = root / "target/qwen_gdn_linear_attn.py"
    if (
        checksum(p)
        != "4507fbac7e1d2add9e527a2dd32f46891617bd8d8f3dbab8c27de7bf34a70738"
    ):
        raise ValueError("target baseline changed")
    s = p.read_text()
    i = s.index("        if pos15:\n")
    j = s.index("    def _forward_core_decode_spec_fused_norm", i)
    region = s[i:j]
    gates = json.loads(
        Path(__file__)
        .with_name("qwen38-pos15-recurrent-joint-contract.json")
        .read_text()
    )
    insert = """        joint = apply_pos15 and Path("/ie026-capture/pos15-recurrent-apply").exists()
        if apply_pos15:
            recurrence_ref = REFS[rank]
            focal_slot = int(non_spec_state_indices_tensor[0].item())
            if (non_spec_state_indices_tensor[:num_actual_tokens].numel() != 1
                    or not 0 < focal_slot < len(ssm_state)
                    or ssm_state.ndim != 4 or tuple(ssm_state.shape[1:]) != (24,128,128)
                    or ssm_state.dtype != torch.float32 or ssm_state.stride(0) < 24*128*128
                    or not ssm_state[focal_slot].is_contiguous()
                    or self.tp_size != 2 or mixed_qkv_non_spec.shape != (1,5120)):
                raise ValueError("target recurrence ownership/stride mismatch")
            st=ssm_state[focal_slot]
            pre={"entry_state":digest(st),"a":digest(a[0]),"b":digest(b[0]),
                 "A_log":digest(self.A_log.float()),"dt_bias":digest(self.dt_bias.float())}
            if any(v != recurrence_ref["serial"][k] or v != recurrence_ref["verifier"][k] for k,v in pre.items()):
                raise ValueError("effective row15 recurrence operands drifted")
        if joint:
            from radiance_gdn import _gate_params, recurrent_update
            params=_gate_params(self)
            if (digest(params[0]) != pre["A_log"] or digest(params[1]) != pre["dt_bias"]):
                raise ValueError("native parameter path changed")
            # The kernel sees only two compact slots. Slot zero is the sentinel.
            compact=torch.zeros((2,24,128,128),dtype=st.dtype,device=st.device)
            compact[1].copy_(st)
            scratch_out=torch.empty((1,24,128),dtype=mixed_qkv_non_spec.dtype,device=st.device)
            slot_one=torch.ones((1,1),dtype=torch.int32,device=st.device)
            packet_q,packet_k,packet_v=(x.reshape(1,-1,128).contiguous() for x in (q,k,v))
            recurrent_update(packet_q,packet_k,packet_v,a,b,*params,compact,scratch_out,
                             starts,slot_one,accepted,1,24,8,128**-0.5)
            if (digest(compact[1])!=recurrence_ref["verifier"]["next_state"]
                    or digest(scratch_out)!=recurrence_ref["verifier"]["output"]
                    or torch.count_nonzero(compact[0]).item() or digest(st)!=pre["entry_state"]):
                raise ValueError("native recurrence failed before live commit")
            st.copy_(compact[1])
            out_buf.copy_(scratch_out.view_as(out_buf))
        elif apply_pair:
            from radiance_gdn import _gate_params, recurrent_update"""
    region = once(
        region,
        "        if apply_pair:\n            from radiance_gdn import _gate_params, recurrent_update",
        insert.replace("REFS", repr(gates)),
    )
    post = """        if apply_pos15:
            role="verifier" if joint else "serial"
            state_hash=digest(st)
            output_hash=digest(out_buf)
            if (state_hash!=recurrence_ref[role]["next_state"] or output_hash!=recurrence_ref[role]["output"]):
                raise ValueError("committed position15 state/output differs")
            frame["states"]["position15_recurrent"] = dict(rank=rank,joint=joint,entry=pre["entry_state"],next=state_hash,output=output_hash)
        return
"""
    p.write_text(s[:i] + once(region, "        return\n", post) + s[j:])
    compile(p.read_text(), str(p), "exec")
    gate = root / "gate/check_qwen38_pos15_target.py"
    s = gate.read_text()
    changes = [
        (
            "    if observe.exists() or change.exists():",
            '    recurrent = folder / "pos15-recurrent-apply"\n    if observe.exists() or change.exists() or recurrent.exists():',
        ),
        (
            '("before", "noop", "apply", "apply", "noop", "after")',
            '("before","stock","noop","apply","apply","noop","stock","after")',
        ),
        (
            'scoped = arm in ("noop", "apply")',
            'scoped = arm in ("stock","noop","apply")',
        ),
        (
            '                if arm == "apply":\n                    change.touch',
            '                if arm == "apply": recurrent.touch(exist_ok=False)\n                if arm in ("noop","apply"):\n                    change.touch',
        ),
        (
            '                if arm == "apply":\n                    change.unlink()',
            '                if arm == "apply": recurrent.unlink()\n                if arm in ("noop","apply"): change.unlink()',
        ),
        (
            'expected = CHECKS[mode] if arm == "noop" else stock',
            'expected = CHECKS[mode] if arm == "stock" else stock\n            if arm == "noop": expected = "91a895506c22b783777c16f2a0ebb67cb779c553823928d6f5c0f9fa09c065fc"',
        ),
    ]
    for a, b in changes:
        s = once(s, a, b)
    gate.write_text(s)
    compile(s, str(gate), "exec")
    mf = root / "target/inputs.sha256"
    paths = [Path(x.split("  ", 1)[1]) for x in mf.read_text().splitlines()]
    if not {p, gate}.issubset(paths):
        raise ValueError("unsealed runtime")
    mf.write_text("".join(f"{checksum(k)}  {k}\n" for k in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf), checksum(p)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(stage(p.parse_args().root))
