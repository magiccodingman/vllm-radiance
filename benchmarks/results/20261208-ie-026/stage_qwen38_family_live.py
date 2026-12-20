"""Run the qualified one-row convolution at an admitted secondary site with private state validation."""

import argparse, json
from pathlib import Path
import subprocess
from stage_qwen38_family_conv import stage as baseline
from stage_qwen38_pos15_raw import once
from prepare_qwen38_position15_window import checksum


def stage(root):
    root = root.resolve()
    baseline("control", root)
    t = root / "target"
    model = t / "qwen_gdn_linear_attn.py"
    s = model.read_text()
    contract = json.loads(
        Path(__file__).with_name("qwen38-gdn-convolution-contracts.json").read_text()
    )
    pre = """        family_apply = False
        family_info = family_site(self.prefix)
        if family_info is not None:
            from pathlib import Path as FamilyPath
            from ie026_native_trace import digest as family_digest
            from vllm.distributed import get_tensor_model_parallel_world_size, get_tensor_model_parallel_rank
            owner = get_tensor_model_parallel_rank()
            if owner not in (0,1) or owner!=self.tp_rank or self.tp_size!=2 or get_tensor_model_parallel_world_size()!=2:
                raise ValueError("unexpected family TP ownership")
            refs=CONTRACT
            tref=refs[f"control-{owner}-{layer}"]
            vref=refs[f"mtp-{owner}-{layer}"]
            slot=int(non_spec_state_indices_tensor[0])
            if (non_spec_state_indices_tensor[:num_actual_tokens].numel()!=1 or not 0<slot<len(conv_state)
                    or num_actual_tokens!=1 or tuple(conv_state.shape[1:])!=(5120,3)
                    or tuple(conv_state.stride())!=tuple(tref["strides"])
                    or self.conv1d.bias is not None or mixed_qkv.dtype!=torch.bfloat16):
                raise ValueError("family slot/layout drift")
            values=dict(history=family_digest(conv_state[slot]),current=family_digest(mixed_qkv[0]),weight=family_digest(conv_weights))
            target_match=all(v==tref[k] for k,v in values.items())
            verifier_match=all(v==vref[k] for k,v in values.items())
            family_apply = (layer==1 and FamilyPath("/ie026-capture/gdn-family-apply").exists())
            if layer==1 and not (target_match and verifier_match):
                raise ValueError("layer-one matched inputs lost")
        if apply_pair or apply_pos15 or family_apply:
"""
    s = once(
        s,
        "        if apply_pair or apply_pos15:\n",
        pre.replace("CONTRACT", repr(contract)),
    )
    # The registered positive control preserves its original argument objects.
    anchor = "            q, k, v = conv_update(\n                mixed_qkv, conv_weights, self.conv1d.bias, conv_state, 3,\n                slots, accepted, starts,"
    s = once(
        s,
        anchor,
        """            active_state, active_slots=conv_state, slots
            if family_apply:
                layout=tuple(conv_state.stride())
                span=1+layout[0]+5119*layout[1]+2*layout[2]
                if span*conv_state.element_size()>4*1024**2:
                    raise ValueError("bounded convolution scratch too large")
                active_state=torch.empty_strided((2,5120,3),layout,dtype=conv_state.dtype,device=conv_state.device).zero_()
                active_state[1].copy_(conv_state[slot])
                active_slots=torch.ones_like(slots)
                stock_state=torch.empty_strided((2,5120,3),layout,dtype=conv_state.dtype,device=conv_state.device).zero_()
                stock_state[1].copy_(conv_state[slot])
                stock_row=causal_conv1d_update(mixed_qkv.clone(),stock_state,conv_weights,self.conv1d.bias,
                                               self.activation,conv_state_indices=active_slots,validate_data=False)
                if family_digest(stock_row)!=tref["output"] or family_digest(stock_state[1])!=tref["serial_next"]:
                    raise ValueError("stock shadow missed authenticated output or logical shift")
            q, k, v = conv_update(
                mixed_qkv, conv_weights, self.conv1d.bias, active_state, 3,
                active_slots, accepted, starts,""",
    )
    anchor = '            if apply_pair:\n                frame["states"]["single_row_r4d_applied"] = True'
    s = once(
        s,
        anchor,
        """            if family_apply:
                if (family_digest(mixed_qkv_non_spec)!=vref["output"] or not torch.equal(active_state[1],stock_state[1])
                        or torch.count_nonzero(active_state[0]).item() or torch.count_nonzero(stock_state[0]).item()
                        or family_digest(conv_state[slot])!=tref["history"]):
                    raise ValueError("family output/state failed before commit")
                conv_state[slot].copy_(active_state[1])
                if family_digest(conv_state[slot])!=tref["serial_next"]:
                    raise ValueError("family owned slot update failed")
            if apply_pair:
                frame["states"]["single_row_r4d_applied"] = True""",
    )
    anchor = "        if pos15:\n            actual = digest(mixed_qkv_non_spec[0])"
    s = once(
        s,
        anchor,
        """        if family_info is not None:
            frame["states"].setdefault("family_pos15",{})[str(layer)]=dict(
                rank=owner, applied=family_apply, target_inputs_exact=target_match, verifier_inputs_exact=verifier_match,
                output=family_digest(mixed_qkv_non_spec), next_state=family_digest(conv_state[slot]))
        if pos15:
            actual = digest(mixed_qkv_non_spec[0])""",
    )
    model.write_text(s)
    bound = t / "ie026_gdn_boundary.py"
    s = bound.read_text()
    anchor = '    if role == "control" and path.exists():'
    s = once(
        s,
        anchor,
        '    if Path("/ie026-capture/gdn-family-apply").exists(): path=path.with_suffix(".family.pt")\n'
        + anchor,
    )
    # Preserve .family in the second capture name.
    s = once(
        s,
        'path = path.with_suffix(".repeat.pt")',
        'path = path.with_name(path.stem+".repeat.pt")',
    )
    bound.write_text(s)
    gate = root / "gate/check_qwen38_pos15_target.py"
    s = gate.read_text()
    s = once(
        s,
        "    if observe.exists() or change.exists() or recurrent.exists():",
        '    family = folder / "gdn-family-apply"\n    if observe.exists() or change.exists() or recurrent.exists() or family.exists():',
    )
    s = once(
        s,
        '("before","stock","noop","apply","apply","noop","stock","after")',
        '("before","stock","noop","joint","apply","apply","joint","noop","stock","after")',
    )
    s = s.replace(
        '("stock","noop","apply")', '("stock","noop","joint","apply")'
    ).replace('("noop","apply")', '("noop","joint","apply")')
    s = once(
        s,
        'if arm == "apply": recurrent.touch(exist_ok=False)',
        'if arm in ("joint","apply"): recurrent.touch(exist_ok=False)\n                if arm == "apply": family.touch(exist_ok=False)',
    )
    s = once(
        s,
        'if arm == "apply": recurrent.unlink()',
        'if arm == "apply": family.unlink()\n                if arm in ("joint","apply"): recurrent.unlink()',
    )
    s = once(
        s,
        '            if arm == "apply" and reference is None:',
        '            if arm == "joint": expected = "09b5a6bfcca0112ed0ca7bd399903adb61c3c854a767eb05c5679c9f9b0fdfcc"\n            if arm == "apply" and reference is None:',
    )
    gate.write_text(s)
    for f in (model, bound, gate):
        compile(f.read_text(), str(f), "exec")
    mf = t / "inputs.sha256"
    paths = [Path(x.split("  ", 1)[1]) for x in mf.read_text().splitlines()]
    if not {model, bound, gate}.issubset(paths):
        raise ValueError("unsealed inputs")
    mf.write_text("".join(f"{checksum(k)}  {k}\n" for k in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(stage(parser.parse_args().root))
