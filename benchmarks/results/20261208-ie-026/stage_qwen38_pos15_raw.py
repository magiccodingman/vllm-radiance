"""Restore the small historical convolution capture at the authenticated second row only."""

import argparse
from pathlib import Path
import subprocess
from prepare_qwen38_position15_window import prepare, checksum

RAW = "f4f49f3cf882cad84e7229b1fe4855df4f80183fbda268869a4be2a7f0d93b11"
PASSIVE = "114f17270a3019a74190eba032402723843a75804c49e46d359925f70a1d6142"


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"raw collector source drift at {old!r}")
    return source.replace(old, new)


def prepare_raw(mode, dest):
    dest = dest.resolve()
    src = (
        dest.parent
        / "ie026-qwen38-gdn-operand-replay-R7XypKg6/target/ie026_gdn_boundary.py"
    )
    if checksum(src) != RAW:
        raise ValueError("archived raw collector changed")
    prepare(mode, dest, first_on=(mode == "mtp"))
    dst = dest / "target/ie026_gdn_boundary.py"
    if checksum(dst) != PASSIVE:
        raise ValueError("passive source changed")
    s = src.read_text()
    # Keep the existing per-row stack on both modes and save only the row of interest.
    s = once(
        s,
        'if site == "convolution_split":',
        'if site == "convolution_split" and 15 in frame["positions"]:',
    )
    s = once(
        s,
        '    frame["private_convolution_inputs"] = captures',
        '    if 15 in frame["positions"]:\n        frame["private_convolution_inputs"] = captures',
    )
    s = once(
        s,
        "        captures.append(dict(",
        '        if 15 not in frame["positions"]:\n            continue\n        captures.append(dict(',
    )
    s = once(
        s,
        "            path = Path(f",
        """            if position != 15:
                continue
            expected = MODE == "mtp"
            if (rank not in (0, 1) or frame["positions"] != ([14, 15] if expected else [15])
                    or step != (1 if expected else 2) or entry["accepted"] != 1
                    or entry["verifier_offset"] != int(expected)):
                raise ValueError("position15 raw capture geometry changed")
            path = Path(f""".replace("MODE", repr(mode)),
    )
    s = once(
        s,
        "            flags = os.O_WRONLY",
        """            if path.exists():
                if MODE == "mtp":
                    raise ValueError("duplicate candidate capture")
                path = path.with_suffix(".repeat.pt")
            flags = os.O_WRONLY""".replace("MODE", repr(mode)),
    )
    for old in (
        "mixed[index].detach().cpu().contiguous()",
        "window.detach().cpu().contiguous()",
        "weight.detach().cpu().contiguous()",
        "bias.detach().cpu().contiguous()",
        "value[index].detach().cpu().contiguous()",
    ):
        s = once(
            s, old, old + ".clone()"
        )  # Serialize the requested row, never its parent storage.
    compile(s, str(dst), "exec")
    manifest = dest / "target/inputs.sha256"
    old = f"{PASSIVE}  {dst}\n"
    dst.write_text(s)
    manifest.write_text(once(manifest.read_text(), old, f"{checksum(dst)}  {dst}\n"))
    subprocess.run(["sha256sum", "--check", "--quiet", manifest], check=True)
    return checksum(manifest), checksum(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("control", "mtp"))
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    print(prepare_raw(args.mode, args.dest))
