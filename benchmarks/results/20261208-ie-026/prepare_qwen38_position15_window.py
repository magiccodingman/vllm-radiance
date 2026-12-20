"""Create independent CPU-staged role bundles retaining the archived resource and restore gates."""

import argparse
from pathlib import Path
import shutil
import subprocess
from stage_qwen38_position15 import stage
from prepare_qwen38_all_layer_window import ARCHIVED_WIRES, MODEL, checksum

ROOTS = {
    "control": (
        "ie026-qwen38-attention-cxJpOVyR",
        "833dea8fd72a0f0fd7aedf1524e60f5cf56d682022baa2f98b874ce9e13921d4",
        "74d382640c24c8d913e180d4850c2c4d28b728c3e5c41a4bec83c0846f14ee5a",
    ),
    "mtp": (
        "ie026-qwen38-batched-verifier-uGUkx274",
        "68472771e7d2313f20c06ca0e1136fb694f16219a8a05a8e5ac74feaf41d548e",
        "2c9cf3c28ee7aee6dc3bb08d3414b6a3a2e5beec2b664c36dbb66e2b5e1c4d8a",
    ),
}


def prepare(mode, dest, *, all_off=False, first_on=False):
    if first_on and (all_off or mode != "mtp"):
        raise ValueError("first-on requires independent MTP worker")
    if all_off and mode != "mtp":
        raise ValueError("all-off repeat control requires MTP")
    dest = dest.resolve()
    scope = dest.parent
    role, manifest, runner = ROOTS[mode]
    src = scope / role
    manifest_path = src / "target/inputs.sha256"
    archive = scope / "ie026-qwen38-mtp-localize-zTP02K03"
    external = {MODEL, *(archive / n for n in ARCHIVED_WIRES)}
    if (
        dest.exists()
        or checksum(manifest_path) != manifest
        or checksum(src / "run.sh") != runner
        or checksum(src / "stream.py")
        != "683aa3c1e0dbbff1d9be33130a85caa4951460eaa348972c2cc20271bf84b9ae"
    ):
        raise ValueError("source custody or destination changed")
    paths = []
    for line in manifest_path.read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = Path(name)
        if (
            path.is_symlink()
            or (not path.is_relative_to(src) and path not in external)
            or checksum(path) != digest
        ):
            raise ValueError("unexpected input or source drift")
        paths.append(path)
    for name, digest in ARCHIVED_WIRES.items():
        if checksum(archive / name) != digest:
            raise ValueError("unmarked wire drift")
    dest.mkdir(mode=0o700)
    (dest / "capture" / mode).mkdir(parents=True, mode=0o700)
    sealed = set(external)
    for path in set(paths) | {src / "run.sh", src / "stream.py"}:
        if path in external:
            continue
        out = dest / path.relative_to(src)
        out.parent.mkdir(exist_ok=True)
        if out.name == "ie026_native_layers.py":
            out.write_text(stage(path.read_text(), mode))
        elif path == src / "run.sh":
            text = path.read_text()
            loop = (
                "for mode in control mtp; do"
                if mode == "control"
                else "for mode in mtp; do"
            )
            if text.count(loop) != 1 or text.count('"$r/gate/mtp.py"') != 1:
                raise ValueError("runner changed")
            out.write_text(
                text.replace(loop, f"for mode in {mode}; do").replace(
                    '"$r/gate/mtp.py"', '"$r/gate/check_qwen38_position15_wire.py"'
                )
            )
        else:
            shutil.copy2(path, out)
        sealed.add(out)
    for name in (
        "check_qwen38_position15_wire.py",
        "check_qwen38_control_fidelity.py",
        "qwen38_mtp_wire_capture.py",
    ):
        out = dest / "gate" / name
        shutil.copy2(Path(__file__).with_name(name), out)
        sealed.add(out)
    if all_off or first_on:
        option = "--all-off" if all_off else "--first-on"
        runner = dest / "run.sh"
        anchor = '"$r/gate/check_qwen38_position15_wire.py" "$mode"'
        current = runner.read_text()
        if current.count(anchor) != 1:
            raise ValueError("wire invocation changed")
        runner.write_text(
            current.replace(anchor, anchor.replace(' "$mode"', f' {option} "$mode"'))
        )
    output = dest / "target/inputs.sha256"
    output.write_text("".join(f"{checksum(p)}  {p}\n" for p in sorted(sealed)))
    subprocess.run(["sha256sum", "--check", "--quiet", output], check=True)
    for p in (dest / "run.sh", dest / "target/launch.sh"):
        subprocess.run(["bash", "-n", p], check=True)
    return checksum(output), checksum(dest / "target/ie026_native_layers.py")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=ROOTS)
    p.add_argument("dest", type=Path)
    p.add_argument("--all-off", action="store_true")
    p.add_argument("--first-on", action="store_true")
    a = p.parse_args()
    print(prepare(a.mode, a.dest, all_off=a.all_off, first_on=a.first_on))
