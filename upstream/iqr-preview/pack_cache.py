"""Local cache of already verified IQ5R expert packs, one bank per rank.

Only enable in private scratch. Fingerprint the pinned input file's identity
plus the packer and ABI. A malformed entry aborts before the plugin sees it.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def identity(f, host_path):
    from radiance_iqr import SHA256

    st = os.fstat(f.fileno())
    here = Path(__file__).parent
    key = (SHA256, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    digest = hashlib.sha256(repr(key).encode())
    for path in (host_path, __file__, here / "iq5r_experts.py", here / "radiance_iqr.py"):
        digest.update(hashlib.sha256(Path(path).read_bytes()).digest())
    return digest.hexdigest()


def cached_bank(root, key, build):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    folder = Path(root) / key
    data = folder / "bank.safetensors"
    receipt = folder / "sha256"

    def checksum(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    if not folder.exists():
        bank = build()
        planes = {}
        layout = []
        for i, row in enumerate(bank):
            if "bf16" in row:
                layout.append(None)
                planes[f"{i}.bf16"] = row["bf16"].contiguous()
            else:
                layout.append([row["weight"][0], row["scale"][0]])
                for kind in ("weight", "scale"):
                    planes[f"{i}.{kind}"] = row[kind][1]
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            tmp = Path(tmp)
            path = tmp / data.name
            save_file(planes, str(path), metadata={"key": key, "layout": json.dumps(layout)})
            (tmp / receipt.name).write_text(checksum(path))
            # Check serialization against every native byte before publication.
            back = load_file(str(path), device="cpu")
            for name, original in planes.items():
                if not torch.equal(original.view(torch.uint8), back[name].view(torch.uint8)):
                    raise ValueError(f"pack serialization mismatch {key} {name}")
            tmp.rename(folder)
        return bank
    if checksum(data) != receipt.read_text():
        raise ValueError(f"pack checksum mismatch {key}")
    with safe_open(str(data), framework="pt", device="cpu") as stream:
        meta = stream.metadata()
    layout = json.loads(meta["layout"])
    if meta["key"] != key or len(layout) != 256:
        raise ValueError(f"bad pack cache {key}")
    planes = load_file(str(data), device="cpu")
    bank = []
    for i, types in enumerate(layout):
        if types is None:
            bank.append({"bf16": planes.pop(f"{i}.bf16")})
        else:
            bank.append({kind: (dtype, planes.pop(f"{i}.{kind}"))
                         for kind, dtype in zip(("weight", "scale"), types, strict=True)})
    if planes:
        raise ValueError("unexpected packed planes")
    return bank
