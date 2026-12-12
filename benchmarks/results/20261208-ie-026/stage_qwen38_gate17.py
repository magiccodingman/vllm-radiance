"""Stage one passive layer-14 gate projection capture per rank and lane."""

import argparse
from pathlib import Path
import shutil
import subprocess

from stage_qwen38_committed_attention import checksum, once


HOOK = '''
            if (role, packet) in (("control", [17]), ("mtp", [17, 18, 19, 20])):
                layer, = (module for name, module in runner.model.named_modules()
                          if (match := LAYER.search(name)) and int(match[1]) == 14
                          and "DecoderLayer" in type(module).__name__)

                def observe_gate(module, args, result):
                    value, = args
                    out, bias = result
                    weight = module.weight
                    n = len(packet)
                    if (bias is not None or value.ndim != 2 or weight.ndim != 2
                            or value.dtype != torch.bfloat16 or out.dtype != torch.bfloat16
                            or weight.dtype != torch.bfloat16 or value.shape[0] != n
                            or value.shape[1] != weight.shape[1] or out.shape != (n, 48)
                            or weight.shape[0] != 48
                            or sum(x.numel() * x.element_size() for x in (value, weight, out)) > 1048576):
                        raise ValueError("layer-14 gate projection descriptor changed")
                    path = folder / f"gate17-l14-rank{rank}.pt"
                    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    with os.fdopen(fd, "wb") as stream:
                        torch.save(dict(rank=rank, role=role, packet=packet,
                                        input=value.cpu().clone(), output=out.cpu().clone(),
                                        weight=weight.cpu().clone()), stream)

                stack.callback(layer.linear_attn.in_proj_ba.register_forward_hook(observe_gate).remove)
'''


def stage(root, source, manifest, role):
    source_manifest = source / "target/inputs.sha256"
    if checksum(source_manifest) != manifest:
        raise ValueError("wrong gate capture predecessor")
    subprocess.run(["sha256sum", "--check", "--quiet", source_manifest], check=True)
    root.mkdir(mode=0o700)
    for name in ("target", "gate"):
        shutil.copytree(source / name, root / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("run.sh", "stream.py"):
        shutil.copy2(source / name, root / name)
    (root / f"capture/{role}").mkdir(parents=True, mode=0o700)
    file = root / "target/ie026_gdn_boundary.py"
    anchor = '            yield\n        if (\n            set(f["layers"]) != set(range(64))'
    staged = once(file.read_text(), anchor, HOOK + anchor)
    compile(staged, str(file), "exec")
    file.write_text(staged)
    entries = []
    for line in source_manifest.read_text().splitlines():
        _, name = line.split("  ", 1)
        path = Path(name)
        if path.is_relative_to(source):
            local = root / path.relative_to(source)
            if not local.exists():
                local.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, local)
            path = local
        entries.append(path)
    if file not in entries:
        raise ValueError("gate observer missing from manifest")
    out = root / "target/inputs.sha256"
    out.write_text("".join(f"{checksum(path)}  {path}\n" for path in entries))
    subprocess.run(["sha256sum", "--check", "--quiet", out], check=True)
    return checksum(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("manifest")
    parser.add_argument("role", choices=("control", "mtp"))
    print(stage(**vars(parser.parse_args())))
