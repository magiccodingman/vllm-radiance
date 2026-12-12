"""Add passive layer-three attention receipts to the sealed position-17 pair."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess

from stage_qwen38_pos15_raw import once


SOURCES = {
    "control": (
        "ie026-q38-band-failure-PhiYM2ZR-target",
        "af9f67f88541e3f4db5f0f6717f0bf72869c9b9b66667decc98a7684172f0f67",
    ),
    "mtp": ("ie026-q38-packet1720-mtp-G8kx27VZ", None),
}

ATTENTION_HOOKS = '''
            expected_packet = [17] if role == "control" else [17, 18, 19, 20]
            if packet == expected_packet:
                layer, = (module for name, module in runner.model.named_modules()
                          if (match := LAYER.search(name)) and int(match[1]) == 3
                          and "DecoderLayer" in type(module).__name__)
                attention = layer.self_attn
                if type(attention).__name__ != "Qwen3NextAttention":
                    raise ValueError("committed attention descriptor changed")
                stages = {}

                def attention_tap(site):
                    def record(_module, args, output):
                        if site in stages:
                            raise ValueError("duplicate committed attention tap")
                        stages[site] = dict(inputs=fingerprints(args, [0]),
                                            output=fingerprints(output, [0]))
                        if site == "output":
                            if list(stages) != ["qkv", "core", "output"]:
                                raise ValueError("incomplete committed attention stages")
                            path = folder / f"attention17-rank{rank}.jsonl"
                            payload = json.dumps(dict(rank=rank, role=role,
                                                      packet=packet, stages=stages)) + "\\n"
                            if len(payload) > 8192 or (path.exists() and path.stat().st_size > 32768):
                                raise ValueError("committed attention receipt exceeds bound")
                            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                            with os.fdopen(fd, "a") as stream:
                                stream.write(payload)
                    return record

                for site, module in (("qkv", attention.qkv_proj), ("core", attention.attn),
                                     ("output", attention.o_proj)):
                    stack.callback(module.register_forward_hook(attention_tap(site)).remove)
'''


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(role, root, verifier_manifest):
    source_name, expected = SOURCES[role]
    source = root.parent / source_name
    manifest = source / "target/inputs.sha256"
    if checksum(manifest) != (expected or verifier_manifest):
        raise ValueError("unexpected predecessor manifest")
    subprocess.run(["sha256sum", "--check", "--quiet", manifest], check=True)
    root.mkdir(mode=0o700)
    for name in ("target", "gate"):
        shutil.copytree(source / name, root / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("run.sh", "stream.py"):
        shutil.copy2(source / name, root / name)
    (root / f"capture/{role}").mkdir(parents=True, mode=0o700)
    boundary = root / "target/ie026_gdn_boundary.py"
    anchor = '            yield\n        if (\n            set(f["layers"]) != set(range(64))'
    patched = once(boundary.read_text(), anchor, ATTENTION_HOOKS + anchor)
    compile(patched, str(boundary), "exec")
    entries = []
    for line in manifest.read_text().splitlines():
        _, raw_path = line.split("  ", 1)
        path = Path(raw_path)
        if path.is_relative_to(source):
            destination = root / path.relative_to(source)
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
            path = destination
        entries.append(path)
    if boundary not in entries:
        raise ValueError("attention observer is outside the sealed inputs")
    boundary.write_text(patched)
    local_manifest = root / "target/inputs.sha256"
    local_manifest.write_text("".join(f"{checksum(path)}  {path}\n" for path in entries))
    subprocess.run(["sha256sum", "--check", "--quiet", local_manifest], check=True)
    return checksum(local_manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=SOURCES)
    parser.add_argument("root", type=Path)
    parser.add_argument("verifier_manifest")
    print(stage(**vars(parser.parse_args())))
