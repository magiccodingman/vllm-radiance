"""Prepare a fresh CPU-only diagnostic bundle from the interrupted archived window."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

from stage_qwen38_attention_trace import stage_batched_verifier

ARCHIVE = "ie026-qwen38-batched-verifier-BHAIN6dp"
MANIFEST = "906e1eef0561336338b8a66abbf59e73d6236a1c7c54fb4537bdd196dff56cde"
GENERATED = "cb78abe41165bb2442d598f9d89d726526d26a6569e092f7ffa277a3dcf3689b"
MOUNTED = "8fbe302d987174eb50190da4b6d2f944f8cd27fec64b4e5c27cf0eca421f0dff"
MODEL = Path("/nvme/lexar-2/ai/models/Qwen3.8-27B-FP8-Qwen/config.json")
ARCHIVED_WIRES = {
    "control.private.json": "4bb8983858530647a1211e094eeb69fa2f4cfa912ec26980a35493f2f4da3961",
    "mtp.private.json": "78b21976fef89c4f3e14584f6f2d0455674fb313b6b04d26e7754b47e076d016",
}


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare(archive, dest):
    archive, dest = archive.resolve(), dest.resolve()
    if archive.name != ARCHIVE or dest.parent != archive.parent or dest.exists():
        raise ValueError("require untouched archive and fresh sibling")
    manifest = archive / "target/inputs.sha256"
    if checksum(manifest) != MANIFEST:
        raise ValueError("archived input manifest differs")
    wires = archive.parent / "ie026-qwen38-mtp-localize-zTP02K03"
    for file, expected in ARCHIVED_WIRES.items():
        if checksum(wires / file) != expected:
            raise ValueError("frozen wire corpus differs")
    original = []
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = Path(name)
        if not path.is_relative_to(archive) and path != MODEL:
            raise ValueError("unexpected external manifest input")
        if path.is_symlink() or checksum(path) != expected:
            raise ValueError("frozen source digest differs")
        original.append(path)
    generated = stage_batched_verifier(
        (archive / "target/ie026_native_layers.base.py").read_text()
    )
    installed = generated.replace("FOCAL={13,14,26}", "FOCAL={13,14,18,22,26}")
    if (
        sha256(generated.encode()).hexdigest() != GENERATED
        or sha256(installed.encode()).hexdigest() != MOUNTED
    ):
        raise ValueError("generated or mounted emitter drifted")
    dest.mkdir(mode=0o700)
    (dest / "capture/mtp").mkdir(parents=True, mode=0o700)
    files = []
    for path in original:
        if path == MODEL:
            files.append(path)
            continue
        new = dest / path.relative_to(archive)
        new.parent.mkdir(exist_ok=True)
        if new.name == "ie026_native_layers.py":
            new.write_text(installed)
        else:
            shutil.copy2(path, new)
        files.append(new)
    (dest / "generated.py").write_text(generated)
    files.extend([dest / "generated.py", *(wires / name for name in ARCHIVED_WIRES)])
    for p in (dest / "run.sh", dest / "target/launch.sh"):
        subprocess.run(["bash", "-n", p], check=True)
    (dest / "target/inputs.sha256").write_text(
        "".join(f"{checksum(p)}  {p}\n" for p in files)
    )
    subprocess.run(
        ["sha256sum", "--check", "--quiet", dest / "target/inputs.sha256"], check=True
    )
    print(f"Prepared only: {dest}\nMounted observer: {MOUNTED}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("fresh", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.fresh)
