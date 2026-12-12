"""Capture the live repaired serial row and the actual four-row verifier recurrence."""

import argparse
from hashlib import sha256
from pathlib import Path

PINS = {
    "qwen_gdn_linear_attn.py": "c8e6e97138e0a09cbea28b972abd3625528d8ec656d64387c2a0a240f4b1fba7",
    "radiance_gdn_observed.py": "6fb48b97da57a4418201f52819422444e732d24d63a7bc9f38a188bb660620d0",
    "ie026_gdn_boundary.py": "114f17270a3019a74190eba032402723843a75804c49e46d359925f70a1d6142",
}


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"observer anchor changed: {old.strip()}")
    return source.replace(old, new)


def stage(target, tools, *, pins=PINS, layer=None):
    sources = {}
    for name, pin in pins.items():
        path = target / name
        if sha256(path.read_bytes()).hexdigest() != pin:
            raise ValueError(f"observer source drift: {name}")
        sources[name] = path.read_text()

    helper = (tools / "qwen38_recurrent_capture.py").read_text()
    snapshot = helper[helper.index("def snapshot("):helper.index("def before(")]
    ownership = (tools / "qwen38_pos15_recurrent_capture.py").read_text()
    ownership = ownership[ownership.index("def checked_slots("):ownership.index("def save_recurrent15(")]
    sources["ie026_gdn_boundary.py"] += "\n" + snapshot + ownership + '''
def save_holdout_recurrent(mode, values, slots):
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

    rank = get_tensor_model_parallel_rank()
    if rank not in (0, 1) or get_tensor_model_parallel_world_size() != 2:
        raise ValueError("invalid held-out recurrence TP rank")
    if sum(v.numel() * v.element_size() for v in values.values()) > 8 * 1024**2:
        raise ValueError("held-out recurrence snapshot exceeds eight MiB")
    data = {name: tensor.clone() for name, tensor in snapshot(values).items()}
    path = Path(f"/ie026-capture/rec12-{mode}-rank{rank}.pt")
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
        torch.save(dict(rank=rank, mode=mode, position=12, slots=slots, values=data), stream)
'''

    name = "qwen_gdn_linear_attn.py"
    start = sources[name].index('        gdn_rows(self.prefix,"convolution",mixed_qkv_non_spec)')
    stop = sources[name].index("    def _forward_core_decode_spec_fused_norm", start)
    block = sources[name][start:stop]
    anchor = "        out_buf = core_attn_out[:num_actual_tokens].unsqueeze(1)\n"
    block = replace(block, anchor, anchor + '''        focal_recurrence = frame is not None and frame["states"].get("heldout_conv_applied") is True
        if focal_recurrence:
            from ie026_gdn_boundary import save_holdout_recurrent
            if not 0 < slot < len(ssm_state) or tuple(ssm_state[slot].shape) != (24, 128, 128):
                raise ValueError("invalid held-out serial recurrent slot")
            recurrent_entry = ssm_state[slot].detach().cpu().clone()
''')
    block = replace(block, "        return\n", '''        if focal_recurrence:
            save_holdout_recurrent("control", dict(
                packed=mixed_qkv_non_spec, a=a, b=b, A_log=self.A_log, dt_bias=self.dt_bias,
                entry_state=recurrent_entry, next_state=ssm_state[slot], native_output=out_buf,
            ), (slot,))
        return
''')
    sources[name] = sources[name][:start] + block + sources[name][stop:]

    name = "radiance_gdn_observed.py"
    start = sources[name].index('        gdn_states(self.prefix,"r4d_verifier"')
    stop = sources[name].index("    # ---- chunked prefill", start)
    block = sources[name][start:stop]
    anchor = "        if (zg is not None and nrm is not None and zg.dtype == torch.bfloat16\n"
    block = replace(block, anchor, '''        frame = conv_active(self.prefix)
        focal_recurrence = frame is not None and frame["positions"] == [12, 13, 14, 15]
        if focal_recurrence:
            from ie026_gdn_boundary import checked_slots, save_holdout_recurrent
            if (T != 4 or nseq != 1 or frame["indices"] != [0, 1, 2, 3]
                    or tuple(ssm_state.shape[1:]) != (24, 128, 128)):
                raise ValueError("invalid held-out grouped recurrence geometry")
            owned = checked_slots(sidx[:1], md.num_accepted_tokens, cu, len(ssm_state))
            recurrent_entry = ssm_state[owned[0]].detach().cpu().clone()
''' + anchor)
    block = replace(block, "            self._radiance_normed = True\n", '''            self._radiance_normed = True
            if focal_recurrence:
                raise ValueError("held-out verifier recurrence unexpectedly fused gated norm")
''')
    block = replace(block, "        return True\n", '''        if focal_recurrence:
            save_holdout_recurrent("mtp", dict(
                q=q, k=k, v=v, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
                entry_state=recurrent_entry, next_state=ssm_state[owned[0]], native_output=o,
            ), owned)
        return True
''')
    sources[name] = sources[name][:start] + block + sources[name][stop:]
    if layer is not None:
        for name in ("qwen_gdn_linear_attn.py", "radiance_gdn_observed.py"):
            sources[name] = replace(
                sources[name], "focal_recurrence = frame is not None and ",
                f'focal_recurrence = frame is not None and frame.get("layer") == {layer} and ',
            )
    for name, text in sources.items():
        compile(text, name, "exec")
    for name, text in sources.items():
        (target / name).write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("tools", type=Path)
    stage(**vars(parser.parse_args()))
