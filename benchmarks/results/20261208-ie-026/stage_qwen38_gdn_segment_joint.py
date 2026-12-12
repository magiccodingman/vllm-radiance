"""Admit the marked adjacent GDN sites only after verified two-rank operand agreement."""

import argparse
import json
import subprocess
from pathlib import Path
from prepare_qwen38_position15_window import checksum
from stage_qwen38_layer4_joint import stage as prior
from stage_qwen38_pos15_raw import once


def patch(model, contract):
    tree = model
    start = tree.index("        layer4_apply=False")
    end = tree.index("        return\n", start)
    part = tree[start:end]
    block = """        segment_site=layer in (5,6) and frame is not None and frame["positions"]==[15] and FamilyPath("/ie026-capture/layer2-joint").is_file()
        segment_ref=None
        if segment_site:
            from ie026_native_trace import digest as sd
            from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size, get_tp_group
            sr=get_tensor_model_parallel_rank()
            if sr not in (0,1) or self.tp_rank!=sr or self.tp_size!=2 or get_tensor_model_parallel_world_size()!=2:
                raise ValueError("segment TP ownership")
            segment_ref=SEGREF[str(layer)][sr]
            if num_actual_tokens!=1 or non_spec_state_indices_tensor[:num_actual_tokens].numel()!=1:
                raise ValueError("segment focal placement")
            ss=int(non_spec_state_indices_tensor[0])
            if (not 0<ss<min(len(conv_state),len(ssm_state)) or tuple(conv_state.shape[1:])!=(5120,3)
                    or tuple(conv_state.stride())!=tuple(segment_ref["conv"]["strides"]) or self.conv1d.bias is not None
                    or tuple(ssm_state.shape[1:])!=(24,128,128) or ssm_state.dtype!=torch.float32 or not ssm_state[ss].is_contiguous()
                    or tuple(mixed_qkv.shape)!=(1,5120) or mixed_qkv.dtype!=torch.bfloat16):
                raise ValueError("segment buffer custody")
            sc={k:sd(x) for k,x in (("history",conv_state[ss]),("current",mixed_qkv[0]),("weight",conv_weights))}
            rs={k:sd(x) for k,x in (("entry_state",ssm_state[ss]),("a",a[0]),("b",b[0]),("A_log",self.A_log.float()),("dt_bias",self.dt_bias.float()))}
            mismatch=[k for k,v in sc.items() if v!=segment_ref["conv"][k]]+[k for k,v in rs.items() if v!=segment_ref["rec"][k]]
            # Both ranks take the same correction branch before either writes a slot.
            admission=torch.tensor([int(not mismatch)],device=mixed_qkv.device,dtype=torch.int32)
            torch.distributed.all_reduce(admission,op=torch.distributed.ReduceOp.MIN,group=get_tp_group().device_group)
            admitted=bool(admission.item())
            frame["states"].setdefault("segment_admission",{})[str(layer)]=dict(rank=sr,admitted=admitted,mismatch=mismatch,conv=sc,rec=rs)
            if not admitted and layer==5: raise ValueError("primary layer-five operands diverged")
            if admitted:
                family_info=family_site(self.prefix,capture_only=True)
                if family_info is None or family_info[1:]!=("control",layer,0): raise ValueError("unbound segment focal row")
                layer4_apply=True
"""
    part = once(
        part,
        "        if family_info is not None:\n            from pathlib import Path as FamilyPath",
        block.replace("SEGREF", repr(contract))
        + "        if family_info is not None:\n            from pathlib import Path as FamilyPath",
    )
    part = once(
        part,
        '            tref=refs[f"control-{owner}-{layer}"]',
        """            if segment_site and layer4_apply:
                cr=segment_ref["conv"]
                refs[f"control-{owner}-{layer}"]=dict(cr,output=cr["stock_output"])
                refs[f"mtp-{owner}-{layer}"]=dict(cr,output=cr["verifier_output"])
            tref=refs[f"control-{owner}-{layer}"]""",
    )
    part = once(
        part,
        "            recurrence_ref = ",
        '            recurrence_ref = {"serial":segment_ref["rec"],"verifier":segment_ref["rec"]} if segment_site and layer4_apply else ',
    )
    part = once(
        part,
        '["position15_recurrent_layer4" if layer4_apply',
        '[f"position15_recurrent_layer{layer}" if layer4_apply',
    )
    part = once(
        part,
        '["layer4_joint_recurrent" if layer4_apply',
        '[f"layer{layer}_joint_recurrent" if layer4_apply',
    )
    return tree[:start] + part + tree[end:]


def stage(root, tools, contract):
    prior(root, tools)
    t = root / "target"
    m = t / "qwen_gdn_linear_attn.py"
    b = t / "ie026_gdn_boundary.py"
    if (
        checksum(m)
        != "6f02e4e894cbba20789ca6520d338f97c8999a4c1548d8ae2c5f9d1664cc42ac"
        or checksum(b)
        != "de259c19d5d655790bdcb319555a4ba00131b98049f9ddd7252eaf4f6fd9d982"
    ):
        raise ValueError("wrong joint predecessor")
    bd = once(
        b.read_text(),
        '("1","2","4","5") if capture_only',
        '("1","2","4","5","6") if capture_only',
    )
    bd = once(bd, 'parts[-2] in ("4","5")', 'parts[-2] in ("4","5","6")')
    bd = once(bd, "if layer in (4,5):", "if layer in (4,5,6):")
    bd = once(bd, "if layer not in (2,4):", "if layer not in (2,4,5,6):")
    model = patch(m.read_text(), contract)
    mf = t / "inputs.sha256"
    paths = [Path(l.split("  ", 1)[1]) for l in mf.read_text().splitlines()]
    if not {b, m}.issubset(paths):
        raise ValueError("missing sealed module")
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    for p, src in ((m, model), (b, bd)):
        compile(src, str(p), "exec")
        p.write_text(src)
    mf.write_text("".join(f"{checksum(p)}  {p}\n" for p in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf)


def build_contract(packet, convolution, recurrence, *, extra=(), manifest=None):
    import torch
    from assess_qwen38_gdn_segment_packet import grade
    from assess_qwen38_family_conv import load
    from assess_qwen38_conv_arithmetic import digest

    verified = grade(packet, extra=extra, manifest=manifest) if extra else grade(packet)
    sites = extra or (5, 6)
    if recurrence != verified or len(convolution) != 2 * len(sites):
        raise ValueError("native packet replay missed an authenticated cell")
    contract = {str(i): [None, None] for i in sites}
    for row in convolution:
        l, r = row["layer"], row["rank"]
        if l not in sites or r not in (0, 1) or contract[str(l)][r] is not None:
            raise ValueError("wrong convolution replay inventory")
        ce, parts = load(packet, "mtp", l, r)
        if (
            any(row[k] != digest(ce[k]) for k in ("current", "history", "weight"))
            or row["bias"] is not None
            or row["strides"] != [1048576, 1, 5120]
            or row["single_row_output"] != row["verifier_output"]
            or row["verifier_output"] != digest(torch.cat(parts))
            or row["serial_next"]
            != digest(torch.cat((ce["history"][:, 1:], ce["current"][:, None]), 1))
        ):
            raise ValueError("unbound convolution replay")
        v = torch.load(
            packet / "capture/mtp" / f"rec15-layer{l}-mtp-rank{r}.pt",
            weights_only=True,
            map_location="cpu",
        )["values"]
        rec = dict(
            a=digest(v["a"][1]),
            b=digest(v["b"][1]),
            A_log=digest(v["A_log"].float()),
            dt_bias=digest(v["dt_bias"].float()),
            entry_state=digest(v["entry_state"]),
            next_state=digest(v["next_state"]),
            output=digest(v["native_output"][1]),
        )
        check = next(x for x in verified if x["layer"] == l and x["rank"] == r)
        if [rec[k] for k in ("entry_state", "next_state", "output")] != [
            check[k] for k in ("entry", "next", "output")
        ]:
            raise ValueError("unbound recurrent replay")
        contract[str(l)][r] = dict(conv=row, rec=rec)
    return contract


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fresh", type=Path)
    p.add_argument("tools", type=Path)
    p.add_argument("packet", type=Path)
    p.add_argument("conv_json", type=Path)
    p.add_argument("rec_json", type=Path)
    a = p.parse_args()
    contract = build_contract(
        a.packet,
        json.loads(a.conv_json.read_bytes()),
        json.loads(a.rec_json.read_bytes()),
    )
    print(stage(a.fresh.resolve(), a.tools.resolve(), contract))
