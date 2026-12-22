"""Build self-contained RAD2 packages. Invoke with the root of the verified model snapshots."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

root = Path(sys.argv[1]).resolve()
out = root / "Nanbeige4.3-3B-RAD2-2840e39d"
out.mkdir(exist_ok=True)
image = "sha256:b56da29bb34220667a785a6f0c576ab4ba8d5a371dfea884c1f62b3f79502c51"
for kind in sys.argv[2:]:
    assert kind in ["bf16", "iq8r", "fp8"]
    base = "Nanbeige4.3-3B-" + ("FP8-e50f6164" if kind == "fp8" else "2840e39d")
    draft = "Nanbeige4.3-3B-Dflash2-0cf21492"
    for folder in (base, draft):
        assert (
            (root / folder / "REVISION").read_text().startswith(folder.split("-")[-1])
        )
    recipe = "iq8r.recipe" if kind == "iq8r" else "head.recipe"
    name = f"Nanbeige4.3-3B-{kind.upper()}-DFlash2.rad"
    dest = out / name
    assert not dest.exists()
    tmp = dest.with_suffix(".partial")
    assert not tmp.exists()
    cmd = [
        "sudo",
        "-n",
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--cpus",
        "8",
        "--memory",
        "24g",
        "--memory-swap",
        "24g",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "OMP_NUM_THREADS=8",
        "-v",
        f"{root / base}:/target:ro",
        "-v",
        f"{root / draft}:/draft:ro",
        "-v",
        f"{Path(recipe).resolve()}:/rule:ro",
        "-v",
        f"{out}:/output",
        "-v",
        f"{Path('llama_fp8.so').resolve()}:/opt/radiance/share/radiance/architectures/llama_fp8.so:ro",
        "--entrypoint",
        "rad-convert",
        image,
        "/target",
        "--draft-model",
        "/draft",
        "--recipe",
        "/rule",
        "-o",
        "/output/" + tmp.name,
    ]
    start = time.monotonic()
    with open(kind + ".log", "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    elapsed = time.monotonic() - start
    print(kind, proc.returncode, elapsed, flush=True)
    proc.check_returncode()
    tmp.rename(dest)
    with dest.open("rb") as f:
        meta = dict(
            seconds=elapsed,
            bytes=dest.stat().st_size,
            sha256=hashlib.file_digest(f, "sha256").hexdigest(),
            image=image,
            cpus=8,
            recipe=recipe,
        )
    Path(kind + ".json").write_text(json.dumps(meta, indent=2) + "\n")
