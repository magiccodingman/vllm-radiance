"""Refit static FP32 row scales against unrotated activation second moments."""

import argparse
import ctypes as ct
import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SITES = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.q_proj",
    "attn_v": "self_attn.q_proj",
    "attn_gate": "self_attn.q_proj",
    "ffn_gate_up": "mlp.gate_proj",
    "ffn_down": "mlp.down_proj",
}


def check(value, message):
    if not value:
        raise ValueError(str(message))


def install(candidate, patch, strength=1.0):
    """Apply private scale overrides before load_layer. Call restore after loading."""
    if isinstance(patch, (str, Path)):
        with np.load(patch, allow_pickle=False) as data:
            return install(candidate, data, strength)
    check(candidate.data.mode == "c", "require private mapping")
    check(str(patch["__sha256__"]) == candidate.sha, "different RAD")
    pending = []
    for key in patch:
        if key.startswith("__"):
            continue
        check(key.split(".")[2] in SITES, key)
        planes = candidate.arrays(key)
        check(len(planes) == 5, key)
        old = planes[1].view("<f4")
        fitted = patch[key]
        check(old.shape == fitted.shape == (candidate.plan[key]["shape"][0],), key)
        new = fitted if strength == 1 else old + strength * (fitted - old)
        check(np.isfinite(new).all() and (new > 0).all(), key)
        pending.append((old, old.copy(), new))
    for target, _, new in pending:
        target[:] = new

    def restore():
        for target, saved, _ in pending:
            target[:] = saved

    return restore


def gram(path, width, expected):
    with path.open("rb") as f:
        magic, k, flags, count, a, b = struct.unpack("<8sIIQII", f.read(32))
        check(
            (magic, k, flags, a, b) == (b"RADGRAM2", width, 0, 0, 0) and count > 0, path
        )
    check(path.stat().st_size == width * width * 4 + 32, path)
    raw = np.memmap(path, mode="c", dtype="u1")
    check(hashlib.sha256(raw).hexdigest() == expected, path)
    return raw[32:].view("<f4").reshape(width, width)


def decode(candidate, key, start, rows):
    arrays = candidate.arrays(key)
    n, k = candidate.plan[key]["shape"]
    check(
        len(arrays) == 5 and arrays[1].size == n * 4 and arrays[4].size == k // 32, key
    )
    ptr = (ct.c_void_p * len(arrays))(*(a.ctypes.data for a in arrays))
    out = np.empty((rows, k), dtype=np.float32)
    enc = candidate.obj.enc(candidate.obj.items[key])
    check(enc.startswith(b"trellis") and enc[24:].startswith(b"fwht128"), key)
    check(candidate.native(enc, n, k, ptr, start, rows, out.ctypes.data) == 0, key)
    return out


def ratio_numpy(q, w, h):
    qh = q @ h
    num = (qh * w).sum(axis=1, dtype=np.float64)
    den = (qh * q).sum(axis=1, dtype=np.float64)
    check(np.isfinite(num).all() and np.isfinite(den).all(), "bad products")
    return np.divide(num, den, out=np.ones_like(num), where=(num > 0) & (den > 0))


def fit(candidate, key, teacher, h, batch, device):
    import torch

    n, _k = candidate.plan[key]["shape"]
    old = candidate.arrays(key)[1].view("<f4")
    ratios = []
    for start in range(0, n, batch):
        size = min(n - start, batch)
        q = torch.from_numpy(decode(candidate, key, start, size)).to(device)
        w = teacher[start : start + size].to(device).float()
        qh = q @ h
        num = (qh * w).sum(dim=1, dtype=torch.float64)
        den = (qh * q).sum(dim=1, dtype=torch.float64)
        check(torch.isfinite(num).all() and torch.isfinite(den).all(), key)
        ratios.append(
            torch.where((num > 0) & (den > 0), num / den, 1.0).float().cpu().numpy()
        )
    ratio = np.concatenate(ratios)
    out = old * ratio
    check(np.isfinite(out).all() and (out > 0).all(), key)
    print(
        key,
        "ratio min mean max rms-change",
        ratio.min(),
        ratio.mean(),
        ratio.max(),
        np.mean((ratio - 1) ** 2) ** 0.5,
        flush=True,
    )
    return out


def main():
    import torch
    from candidate import Candidate
    from safetensors import safe_open

    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sites", choices=["attn", "ffn", "all"], default="all")
    parser.add_argument("--grams", type=Path, default=ROOT / "calibration/INT4-full")
    parser.add_argument(
        "--source", type=Path, default=Path("/v5/scratch/INT4-unpacked")
    )
    parser.add_argument("--layers", type=int, nargs="+", default=list(range(52)))
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    check(
        not args.output.exists() and args.batch > 0 and args.batch % 512 == 0,
        args.output,
    )
    torch.set_float32_matmul_precision("highest")
    t0 = time.monotonic()
    candidate = Candidate("INT4", args.model, pilot=True)
    meta = json.loads(args.model.with_suffix(".json").read_text())
    check(meta["sha256"] == candidate.sha, "bad donor")
    index = json.loads((args.source / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    patch = {"__sha256__": np.array(candidate.sha)}
    for i in args.layers:
        receipt = args.grams / "complete.json"
        if not receipt.exists():
            receipt = args.grams / "progress.json"
        rec = json.loads(receipt.read_text())
        check(rec["source"] == "INT4" and i in range(len(rec["layers"])), i)
        prior = None
        h = None
        for suffix, site in SITES.items():
            if args.sites != "all" and not suffix.startswith(args.sites):
                continue
            key = f"blk.{i}.{suffix}.weight"
            plan = candidate.plan[key]
            n, k = plan["shape"]
            if site != prior:
                path = args.grams / f"gram.r0.blk.{i}.{suffix}.bin"
                h = torch.from_numpy(
                    gram(path, k, rec["layers"][i][site]["sha256"])
                ).to(args.device)
                prior = site
            weights = []
            for p in plan["pieces"]:
                name = p["tensor"]
                with safe_open(
                    args.source / index[name], framework="pt", device="cpu"
                ) as f:
                    weight = f.get_tensor(name)
                    check(
                        weight.dtype == torch.bfloat16
                        and list(weight.shape) == p["shape"],
                        name,
                    )
                    weights.append(weight)
            teacher = torch.cat(weights) if len(weights) > 1 else weights[0]
            check(tuple(teacher.shape) == (n, k), key)
            patch[key] = fit(candidate, key, teacher, h, args.batch, args.device)
            del teacher, weights
        print("layer", i, "elapsed", time.monotonic() - t0, flush=True)
        tmp = args.output.with_suffix(".partial")
        with tmp.open("wb") as file:
            np.savez(file, **patch)
    tmp.rename(args.output)


if __name__ == "__main__":
    main()
