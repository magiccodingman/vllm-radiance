"""Extend the existing matched passive layer-one experiment with two bounded raw row captures."""

import argparse
from pathlib import Path
import subprocess
from stage_qwen38_layer1_probe import stage as baseline
from prepare_qwen38_position15_window import checksum
from stage_qwen38_pos15_raw import once


def stage(role, root):
    baseline(role, root)
    t = root.resolve() / "target"
    b = t / "ie026_gdn_boundary.py"
    source = b.read_text()
    source = once(
        source,
        "def rows(prefix,site,*values):",
        "def rows(prefix,site,*values):\n    if site == 'convolution_split': family_split(prefix,values)",
    )
    source = once(
        source,
        "    frame = active(prefix) or layer1(prefix)",
        "    family_history(prefix, storage, mixed, weight, bias, slot, accepted, start, stop)\n    frame = active(prefix) or layer1(prefix)",
    )
    b.write_text(
        source
        + "\n"
        + Path(__file__).with_name("qwen38_family_conv_capture.py").read_text()
    )
    p = t / (
        "qwen_gdn_linear_attn.py" if role == "control" else "radiance_gdn_observed.py"
    )
    s = p.read_text()
    s = once(
        s,
        "from ie026_gdn_boundary import layer1\n        if conv_active(self.prefix) is not None or layer1(self.prefix) is not None:",
        "from ie026_gdn_boundary import layer1, family_site\n        if conv_active(self.prefix) is not None or layer1(self.prefix) is not None or family_site(self.prefix) is not None:",
    )
    if role == "control":
        s = once(
            s,
            "if gdn_active(self.prefix) is not None or layer1(self.prefix) is not None:",
            "if gdn_active(self.prefix) is not None or layer1(self.prefix) is not None or family_site(self.prefix) is not None:",
        )
    p.write_text(s)
    for x in (b, p):
        compile(x.read_text(), str(x), "exec")
    mf = t / "inputs.sha256"
    paths = [Path(x.split("  ", 1)[1]) for x in mf.read_text().splitlines()]
    if not {b, p}.issubset(paths):
        raise ValueError("unsealed collector")
    mf.write_text("".join(f"{checksum(k)}  {k}\n" for k in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    return checksum(mf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("control", "mtp"))
    p.add_argument("root", type=Path)
    a = p.parse_args()
    print(stage(a.role, a.root))
