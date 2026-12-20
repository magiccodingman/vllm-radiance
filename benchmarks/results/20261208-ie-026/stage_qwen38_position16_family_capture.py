"""Stage a read-only family observer on the matched p16 verifier with authenticated config."""

import argparse, shutil, subprocess, json
from pathlib import Path
from prepare_qwen38_position15_window import checksum
from stage_qwen38_pos15_raw import once
from stage_qwen38_gdn_segment_packet import MODEL_CONFIG


def stage(root):
    root = root.resolve()
    base = root.parent / "ie026-q38-p16-mtp-Qp2hB9jL"
    mf = base / "target/inputs.sha256"
    if (
        root.exists()
        or checksum(mf)
        != "9bb993a83ab1a35fcb08cc03bfa03eaec68ea53bc45c6d2c8dabcc0cb4633d6a"
        or checksum(MODEL_CONFIG)
        != "74227dd615bf1ea975aa676bdf355a0379858c12f394b5365cd9dfa5fc2c70bc"
    ):
        raise ValueError("source custody")
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    layers = tuple(
        i
        for i, k in enumerate(
            json.loads(MODEL_CONFIG.read_text())["text_config"]["layer_types"]
        )
        if k == "linear_attention"
    )
    if layers != tuple(i for i in range(64) if i % 4 != 3):
        raise ValueError("source model descriptor")
    root.mkdir(mode=0o700)
    for folder in ("target", "gate"):
        shutil.copytree(
            base / folder, root / folder, ignore=shutil.ignore_patterns("__pycache__")
        )
    for name in ("run.sh", "stream.py", "generated.py"):
        shutil.copy2(base / name, root / name)
    (root / "capture" / "mtp").mkdir(parents=True, mode=0o700)
    t = root / "target"
    b = t / "ie026_gdn_boundary.py"
    m = t / "radiance_gdn_observed.py"
    s = (
        b.read_text()
        + "\nFAMILY16="
        + repr(layers)
        + "\n"
        + Path(__file__).with_name("qwen38_position16_family_capture.py").read_text()
    )
    # The existing verifier emits unchanged legacy digest streams before this archival write.
    s = once(
        s,
        "def save_recurrent15(mode, values, slots, gated=False, *, layer=2):",
        'def save_recurrent15(mode, values, slots, gated=False, *, layer=2):\n    if mode=="mtp" and SIDE16.get() is not None: return',
    )
    model = m.read_text()
    model = once(
        model,
        "        q, k, v = conv_update(mixed_qkv, conv_w, self.conv1d.bias, conv_state,\n                              (4 - 1)",
        """        from ie026_gdn_boundary import family16_before, family16_after
        family16_before(self.prefix,conv_state,mixed_qkv,conv_w,self.conv1d.bias,sidx[:nseq],md.num_accepted_tokens,cu,ssm_state)
        q, k, v = conv_update(mixed_qkv, conv_w, self.conv1d.bias, conv_state,
                              (4 - 1)""",
    )
    model = once(
        model,
        '        state16(self.prefix,ssm_state,sidx[:1],"post")',
        """        family16_after(self.prefix,q,k,v,a,b,A_log,dt_bias,ssm_state,o,sidx[:nseq],did_fuse)
        state16(self.prefix,ssm_state,sidx[:1],"post")""",
    )
    for p, src in ((m, model), (b, s)):
        compile(src, str(p), "exec")
        p.write_text(src)
    paths = []
    for ln in mf.read_text().splitlines():
        _, p = ln.split("  ", 1)
        p = Path(p)
        paths.append(root / p.relative_to(base) if p.is_relative_to(base) else p)
    if not {m, b}.issubset(paths):
        raise ValueError("unsealed observer")
    mf = t / "inputs.sha256"
    mf.write_text("".join(f"{checksum(p)}  {p}\n" for p in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fresh", type=Path)
    print(stage(p.parse_args().fresh))
