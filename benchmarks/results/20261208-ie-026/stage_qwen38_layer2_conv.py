"""Admit aligned layer-two convolution and retain its unmodified serial recurrence."""

import argparse, json
from pathlib import Path
import subprocess
from stage_qwen38_family_joint import stage as baseline
from stage_qwen38_pos15_raw import once
from prepare_qwen38_position15_window import checksum


def stage(root):
    root = root.resolve()
    baseline(root)
    model = root / "target/qwen_gdn_linear_attn.py"
    s = model.read_text()
    start = s.index("        family_apply = False")
    end = s.index("        joint = apply_pos15", start)
    region = s[start:end]
    h = json.loads(
        Path(__file__).with_name("qwen38-pos15-layer2-aligned-serial.json").read_text()
    )
    region = once(
        region,
        "        family_apply = False",
        "        family_apply = False\n        layer2_apply = False",
    )
    anchor = "            if layer==1 and not (target_match and verifier_match):"
    region = once(
        region,
        anchor,
        """            layer2_apply=layer==2 and FamilyPath("/ie026-capture/layer2-conv").exists()
            if layer2_apply:
                if not verifier_match or not FamilyPath("/ie026-capture/gdn-recurrent-family").is_file():
                    raise ValueError("new target trajectory lacks the matched layer-two operands")
                tref=dict(vref,output=SERIAL[owner])
""".replace("SERIAL", repr(h))
        + anchor,
    )
    region = once(
        region,
        "if apply_pair or apply_pos15 or family_apply:",
        "if apply_pair or apply_pos15 or family_apply or layer2_apply:",
    )
    if region.count("            if family_apply:") != 2:
        raise ValueError("compact convolution scope drift")
    region = region.replace(
        "            if family_apply:", "            if family_apply or layer2_apply:"
    )
    region = once(
        region,
        "rank=owner, applied=family_apply,",
        "rank=owner, applied=(family_apply or layer2_apply),",
    )
    pre = """        if layer2_apply:
            from ie026_gdn_boundary import save_recurrent15
            slot2 = int(non_spec_state_indices_tensor[0])
            if not 0<slot2<len(ssm_state) or tuple(ssm_state.shape[1:])!=(24,128,128):
                raise ValueError("unexpected layer-two recurrent ownership")
            before2=ssm_state[slot2].detach().cpu().clone()
"""
    s = s[:start] + region + pre + s[end:]
    end = s.index("    def _forward_core_decode_spec_fused_norm", start)
    s = (
        s[:start]
        + once(
            s[start:end],
            "        return\n",
            """        if layer2_apply:
            frame["states"]["layer2_serial_recurrent"] = dict(slot=slot2,
                packed=family_digest(mixed_qkv_non_spec),a=family_digest(a),b=family_digest(b),
                entry_state=family_digest(before2),next_state=family_digest(ssm_state[slot2]),
                native_output=family_digest(out_buf))
            save_recurrent15("control",dict(packed=mixed_qkv_non_spec,a=a,b=b,A_log=self.A_log,dt_bias=self.dt_bias,
                                 entry_state=before2,next_state=ssm_state[slot2],native_output=out_buf.reshape(-1,128)),(slot2,))
        return
""",
        )
        + s[end:]
    )
    model.write_text(s)
    boundary = root / "target/ie026_gdn_boundary.py"
    s = boundary.read_text()
    a = '    if Path("/ie026-capture/gdn-recurrent-family").exists(): path=path.with_name(path.stem+".joint.pt")'
    s = once(
        s,
        a,
        a
        + '\n    if Path("/ie026-capture/layer2-conv").exists(): path=path.with_name(path.stem+".layer2.pt")',
    )
    old = Path(__file__).with_name("qwen38_recurrent_capture.py").read_text()
    snapshot = old[old.index("def snapshot(") : old.index("def before(")]
    collector = (
        Path(__file__).with_name("qwen38_pos15_recurrent_capture.py").read_text()
    )
    collector = once(collector, "from qwen38_recurrent_capture import snapshot\n", "")
    collector = once(
        collector,
        'f"rec15-{mode}-rank{rank}.pt"',
        'f"rec15-layer2-{mode}-rank{rank}.pt"',
    )
    collector = once(
        collector,
        "                slots=slots,",
        "                layer=2, slots=slots,",
    )
    boundary.write_text(s + "\n" + snapshot + "\n" + collector)
    wire = root / "gate/check_qwen38_pos15_target.py"
    s = wire.read_text()
    s = once(
        s,
        "    if observe.exists()",
        '    layer2 = folder/"layer2-conv"\n    if layer2.exists(): raise ValueError("stale layer-two sentinel")\n    if observe.exists()',
    )
    a = '("before","stock","noop","joint","conv1","apply","apply","conv1","joint","noop","stock","after")'
    s = once(s, a, a.replace('"apply","apply"', '"pair","apply","apply","pair"'))
    for old in (
        '("stock","noop","joint","conv1","apply")',
        '("joint","conv1","apply")',
        '("conv1","apply")',
        '("noop","joint","conv1","apply")',
    ):
        s = s.replace(old, old.replace('"apply"', '"pair","apply"'))
    s = once(
        s,
        'if arm == "apply": extension.touch(exist_ok=False)',
        'if arm in ("pair","apply"): extension.touch(exist_ok=False)\n                if arm == "apply": layer2.touch(exist_ok=False)',
    )
    s = once(
        s,
        'if arm == "apply": extension.unlink()',
        'if arm == "apply": layer2.unlink()\n                if arm in ("pair","apply"): extension.unlink()',
    )
    s = once(
        s,
        '            if arm == "apply" and reference is None:',
        '            if arm == "pair": expected="54a3fce093a5af080bca1382d5b1028a91d1d80dca32d37dbcf0e505eca4dc5a"\n            if arm == "apply" and reference is None:',
    )
    wire.write_text(s)
    for p in (model, boundary, wire):
        compile(p.read_text(), str(p), "exec")
    mf = root / "target/inputs.sha256"
    paths = [Path(x.split("  ", 1)[1]) for x in mf.read_text().splitlines()]
    if not {model, boundary, wire}.issubset(paths):
        raise ValueError("unsealed source")
    mf.write_text("".join(f"{checksum(p)}  {p}\n" for p in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(stage(parser.parse_args().root))
