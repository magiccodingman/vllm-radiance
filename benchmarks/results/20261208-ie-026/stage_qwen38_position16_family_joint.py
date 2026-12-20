"""Bind position 16 to the established one-row kernels through a separate request-local frame."""

import argparse, json, subprocess
from pathlib import Path
from stage_qwen38_position16_side import stage as passive
from stage_qwen38_pos15_raw import once
from prepare_qwen38_position15_window import checksum


def build_contract(root, results):
    import torch
    from assess_qwen38_position16_family_capture import GDN, grade, load_graded
    from assess_qwen38_conv_arithmetic import digest

    cells = grade(root)
    if len(results) != len(cells):
        raise ValueError("wrong replay inventory")
    out = {}
    for cell, row in zip(cells, results, strict=True):
        l, r = cell["layer"], cell["rank"]
        if (row["layer"], row["rank"], row["position"]) != (l, r, 16):
            raise ValueError("misbound replay")
        live, packet = load_graded(root, cell)
        v = packet["values"]
        e = live["entry"]

        def check(k, w):
            if row[k] != w:
                raise ValueError("wrong offline " + k)

        for k in ("current", "history", "weight"):
            check(k, digest(e[k]))
        expected = digest(torch.cat([v[k][2].flatten() for k in ("q", "k", "v")]))
        for k in ("verifier_output", "compact_output"):
            check(k, expected)
        check(
            "serial_next",
            digest(torch.cat((e["history"][:, 1:], e["current"][:, None]), dim=1)),
        )
        for k, f in (
            ("recurrence_entry", "entry_state"),
            ("recurrence_next", "next_state"),
            ("recurrence_output", "core"),
        ):
            check(k, cell[f])
        if not 0 <= row["stock_differing_words"] <= 5120 or (
            row["stock_differing_words"] == 0
        ) != (row["stock_output"] == expected):
            raise ValueError("stock replay inconsistent")
        conv = {
            k: row[k]
            for k in (
                "current",
                "history",
                "weight",
                "stock_output",
                "verifier_output",
                "serial_next",
            )
        }
        conv.update(strides=[1048576, 1, 5120], bias=None)
        rec = dict(
            a=digest(v["a"][2]),
            b=digest(v["b"][2]),
            A_log=digest(v["A_log"].float()),
            dt_bias=digest(v["dt_bias"].float()),
            entry_state=cell["entry_state"],
            next_state=cell["next_state"],
            output=cell["core"],
        )
        out.setdefault(str(l), {})[r] = dict(conv=conv, rec=rec)
    if tuple(map(int, out)) != GDN or any(
        set(rankmap) != {0, 1} for rankmap in out.values()
    ):
        raise ValueError("incomplete model inventory")
    return out


def patch(model, contract):
    start = model.index("        segment_site=layer in ")
    end = model.index("        return\n", start)
    s = model[start:end]
    s = once(
        s,
        "        segment_ref=None",
        """        from ie026_gdn_boundary import SIDE16, agree16
        side16=SIDE16.get()
        if side16 is not None:
            if (side16["role"],side16["position"],side16["width"],side16["index"])!=("control",16,1,0) or frame is not None:
                raise ValueError("position16 side frame custody")
            if str(layer) not in CONTRACT16 or self.prefix.split(".")[-3:]!=["layers",str(layer),"linear_attn"]:
                raise ValueError("not an admitted GDN descriptor")
            frame={"states":side16.setdefault("_verified16",{})}
            segment_site=True
        segment_ref=None""".replace("CONTRACT16", "P16_REFS"),
    )
    line = next(l for l in s.splitlines() if l.startswith("            segment_ref="))
    s = once(
        s,
        line,
        "            segment_ref=P16_REFS[str(layer)][sr] if side16 is not None else ("
        + line.split("=", 1)[1]
        + ")",
    )
    s = once(
        s,
        "            previous=frame",
        """            if side16 is not None and side16["rank"]!=sr: raise ValueError("wrong p16 rank")
            previous=frame""",
    )
    anchor = next(
        x for x in s.splitlines() if x.startswith("            if layer in (8,")
    )
    s = once(
        s, anchor, anchor.replace("if layer in", "if side16 is not None or layer in")
    )
    s = once(
        s,
        "if not admitted and layer==5:",
        "if not admitted and layer==5 and side16 is None:",
    )
    s = once(
        s,
        "                family_info=family_site(self.prefix,capture_only=True)",
        "                family_info=(frame,'control',layer,0) if side16 is not None else family_site(self.prefix,capture_only=True)",
    )
    s = once(
        s,
        "            if layer2_apply:\n",
        "            if side16 is not None: family_apply=layer2_apply=False\n            if layer2_apply:\n",
    )
    s = once(
        s,
        'if family_digest(stock_row)!=tref["output"] or family_digest(stock_state[1])!=tref["serial_next"]:',
        'if not agree16(family_digest(stock_row)==tref["output"] and family_digest(stock_state[1])==tref["serial_next"],mixed_qkv,side16):',
    )
    for start_phrase, end_phrase, operand in (
        (
            'if (family_digest(mixed_qkv_non_spec)!=vref["output"]',
            'or family_digest(conv_state[slot])!=tref["history"]):',
            "mixed_qkv",
        ),
        (
            'if (digest(compact[1])!=recurrence_ref["verifier"]["next_state"]',
            'or torch.count_nonzero(compact[0]).item() or digest(st)!=pre["entry_state"]):',
            "st",
        ),
    ):
        i = s.index(start_phrase)
        j = s.index(end_phrase, i) + len(end_phrase)
        expr = s[i + 3 : j - 1]
        s = s[:i] + f"if not agree16(not {expr},{operand},side16):" + s[j:]
    # Receipt labels stay native to the position under test. Historical calls keep their keys.
    s = once(
        s,
        'setdefault("family_pos15",{})',
        'setdefault("family_pos16" if side16 is not None else "family_pos15",{})',
    )
    s = once(
        s,
        '[f"position15_recurrent_layer{layer}" if layer4_apply',
        '[f"position16_recurrent_layer{layer}" if side16 is not None else f"position15_recurrent_layer{layer}" if layer4_apply',
    )
    # Stage stores strict hashes, not another 300+ MiB copy of rank-local recurrent tensors.
    s = once(
        s,
        '            save_recurrent15("control",dict(packed=mixed_qkv_non_spec',
        '            if side16 is None: save_recurrent15("control",dict(packed=mixed_qkv_non_spec',
    )
    s = once(
        s,
        "from ie026_gdn_boundary import SIDE16, agree16",
        "from ie026_gdn_boundary import SIDE16, agree16, P16_REFS",
    )
    return model[:start] + s + model[end:]


def stage(root, contract):
    from assess_qwen38_position16_side import PREV

    passive(root, "control")
    t = root / "target"
    b = t / "ie026_gdn_boundary.py"
    m = t / "qwen_gdn_linear_attn.py"
    base = root.parent / "ie026-q38-p16-control-hQT5d3Pz/target"
    if any(checksum(x) != checksum(base / x.name) for x in (b, m)):
        raise ValueError("wrong frozen p16 target")
    src = patch(m.read_text(), contract)
    bound = (
        b.read_text()
        + "\nP16_REFS="
        + repr(contract)
        + """
def agree16(ok, value, side):
    if side is None: return ok
    from vllm.distributed import get_tp_group
    passed=torch.tensor([int(bool(ok))],device=value.device,dtype=torch.int32)
    torch.distributed.all_reduce(passed,op=torch.distributed.ReduceOp.MIN,group=get_tp_group().device_group)
    return bool(passed.item())
"""
    )
    anchor = '        path = folder / f"position16-rank{rank}.jsonl"'
    bound = once(
        bound,
        anchor,
        """        if "_verified16" in frame:
            observed=frame.pop("_verified16")
            with os.fdopen(os.open(folder/f"correction16-rank{rank}.jsonl",os.O_APPEND|os.O_WRONLY|os.O_CREAT,0o600),"a") as receipt:
                print(json.dumps(dict(rank=rank,role=role,position=16,states=observed)),file=receipt)
"""
        + anchor,
    )
    mf = t / "inputs.sha256"
    paths = [Path(l.split("  ", 1)[1]) for l in mf.read_text().splitlines()]
    if not {b, m}.issubset(paths):
        raise ValueError("unsealed p16 source")
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    for p, v in ((m, src), (b, bound)):
        compile(v, str(p), "exec")
        p.write_text(v)
    mf.write_text("".join(f"{checksum(p)}  {p}\n" for p in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("fresh", "verifier", "native"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    print(
        stage(
            a.fresh.resolve(),
            build_contract(a.verifier, json.loads(a.native.read_bytes())),
        )
    )
