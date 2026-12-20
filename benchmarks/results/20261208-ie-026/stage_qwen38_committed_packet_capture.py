"""Derive a passive accepted-three verifier from the authenticated matched rollover worker."""

import argparse, json, shutil, subprocess
from pathlib import Path
from prepare_qwen38_position15_window import checksum
from stage_qwen38_gdn_segment_packet import MODEL_CONFIG
from stage_qwen38_pos15_raw import once
from assess_qwen38_packet_rollover import MANIFEST, observer_span


def stage(root, base=None, source_manifest=None, start=17):
    accepted = {17: 3, 21: 4}[start]
    root = root.resolve()
    if (base is None) != (source_manifest is None):
        raise ValueError("an alternate verifier requires its exact manifest")
    base = base.resolve() if base is not None else root.parent / "ie026-q38-packet1720-mtp-G8kx27VZ"
    mf = base / "target/inputs.sha256"
    if (
        root.exists()
        or checksum(mf) != (source_manifest or MANIFEST["mtp"])
        or checksum(MODEL_CONFIG)
        != "74227dd615bf1ea975aa676bdf355a0379858c12f394b5365cd9dfa5fc2c70bc"
    ):
        raise ValueError("wrong frozen verifier/config")
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    _, last = observer_span(base)
    selected = [i for i in range(4) if start + i <= last + 1]
    sites = tuple(
        i
        for i, v in enumerate(
            json.loads(MODEL_CONFIG.read_text())["text_config"]["layer_types"]
        )
        if v == "linear_attention"
    )
    if sites != tuple(x for x in range(64) if x % 4 != 3):
        raise ValueError("model descriptor")
    root.mkdir(mode=0o700)
    for d in ("target", "gate"):
        shutil.copytree(
            base / d, root / d, ignore=shutil.ignore_patterns("__pycache__")
        )
    for n in ("stream.py", "run.sh"):
        shutil.copy2(base / n, root / n)
    (root / "capture/mtp").mkdir(parents=True, mode=0o700)
    t = root / "target"
    b = t / "ie026_gdn_boundary.py"
    m = t / "radiance_gdn_observed.py"
    bs = (
        b.read_text()
        + f"\nBAND_LAYERS={sites!r}\n"
        + f"BAND_PACKET={list(range(start, start + 4))!r}\n"
        + f"BAND_ACCEPTED={accepted}\nBAND_SELECTED={selected!r}\n"
        + Path(__file__).with_name("qwen38_committed_packet_capture.py").read_text()
    )
    src = m.read_text()
    anchor = "        q, k, v = conv_update(mixed_qkv, conv_w, self.conv1d.bias, conv_state,\n                              (4 - 1)"
    src = once(
        src,
        anchor,
        "        from ie026_gdn_boundary import band_before,band_after\n        band_before(self.prefix,conv_state,mixed_qkv,conv_w,self.conv1d.bias,ssm_state,sidx[:nseq],cu,md.num_accepted_tokens)\n"
        + anchor,
    )
    anchor = '        if roll0(self.prefix) is not None: roll_state(self.prefix,ssm_state,sidx[:nseq],int(md.num_accepted_tokens[0]),cu.tolist(),"post")'
    src = once(
        src,
        anchor,
        "        band_after(self.prefix,q,k,v,a,b,A_log,dt_bias,ssm_state,o,sidx[:nseq],cu,md.num_accepted_tokens,did_fuse)\n"
        + anchor,
    )
    for p, x in ((b, bs), (m, src)):
        compile(x, str(p), "exec")
        p.write_text(x)
    paths = []
    for ln in mf.read_text().splitlines():
        _, name = ln.split("  ", 1)
        path = Path(name)
        if path.is_relative_to(base):
            destination = root / path.relative_to(base)
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
            path = destination
        paths.append(path)
    if not {m, b}.issubset(paths):
        raise ValueError("unsealed capture")
    mf = t / "inputs.sha256"
    mf.write_text("".join(f"{checksum(p)}  {p}\n" for p in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--source-manifest")
    p.add_argument("--start", type=int, choices=(17, 21), default=17)
    print(stage(**vars(p.parse_args())))
