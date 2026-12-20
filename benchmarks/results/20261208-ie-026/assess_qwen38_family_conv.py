"""Authenticate family records and label shared-input and conditional held-out comparisons."""

import argparse, json
from pathlib import Path
import torch
from assess_qwen38_position15 import read
from assess_qwen38_conv_arithmetic import digest
from prepare_qwen38_position15_window import checksum

MANIFEST = {
    "control": "55c3f143a3956e0e89e1992184c7585dbaca9857bd136fa92fad480a5298f771",
    "mtp": "279ce30def892e30512921a5c2974af36c2aba03838031f4745f188929d37b3f",
}


def load(root, mode, layer, rank, extra=""):
    path = root / "capture" / mode / f"conv-l{layer}-rank{rank}-pos15{extra}.pt"
    if (
        path.is_symlink()
        or path.stat().st_mode & 0o077
        or not 0 < path.stat().st_size < 1024**2
    ):
        raise ValueError("unexpected private file")
    v = torch.load(path, weights_only=True, map_location="cpu")
    if (v["role"], v["layer"], v["rank"], v["position"]) != (mode, layer, rank, 15):
        raise ValueError("misbound raw row")
    return v["entry"], v["qkv"]


def row_record(root, role, layer, rank, ref=None):
    records = []
    for suffix in ["", ".repeat"] if role == "control" else [""]:
        e, qkv = load(root, role, layer, rank, suffix)
        if (
            tuple(e["current"].shape) != (5120,)
            or any(
                v.dtype != torch.bfloat16
                for v in (e["current"], e["history"], e["weight"], *qkv)
            )
            or e["bias"] is not None
            or tuple(e["history"].shape) != (5120, 3)
            or tuple(e["weight"].shape) != (5120, 4)
            or [x.numel() for x in qkv] != [1024, 1024, 3072]
            or e["accepted"] != 1
            or e["verifier_offset"] != int(role == "mtp")
        ):
            raise ValueError("family row descriptor differs")
        h = {k: digest(e[k]) for k in ("history", "weight", "current")}
        h["output_parts"] = [digest(v) for v in qkv]
        if ref is not None and (
            h["current"] != ref["conv_current"][0][0]
            or [h["history"], h["weight"], None]
            != [x[0] for x in ref["convolution_operands"]]
            or h["output_parts"] != [x[0] for x in ref["convolution_split"]]
        ):
            raise ValueError("raw evidence differs from retained focal stream")
        records.append(h)
    if any(x != records[0] for x in records):
        raise ValueError("target raw repeats differ")
    return dict(rank=rank, layer=layer, **records[0])


def qualify(root, role):
    old = root.resolve().parent / f"ie026-q38-l1-{role}-hwBLNAwE"
    cap = root / "capture" / role
    mf = root / "target/inputs.sha256"
    stream = json.loads((root / "restored-stream.json").read_bytes())
    if (
        checksum(mf) != MANIFEST[role]
        or (root / "exit-status.txt").read_text().strip() != "0"
        or (root / "watchdog-stop").exists()
        or not stream["done"]
        or stream["finish_events"] != 1
        or stream["content_chunks"] < 1
        or read(root / f"{role}.json") != read(old / f"{role}.json")
    ):
        raise ValueError("wire, manifest or restoration failed")
    for ln in mf.read_text().splitlines():
        h, p = ln.split("  ", 1)
        if checksum(Path(p)) != h:
            raise ValueError("sealed input changed")
    out = []
    for rank in (0, 1):
        for k in ("rank", "layers-rank", "gdn0-rank", "layer1-rank"):
            n = f"{k}{rank}.jsonl"
            if read(cap / n) != read(old / "capture" / role / n):
                raise ValueError("native historical transcript differs")
        ref = read(old / "capture" / role / f"layer1-rank{rank}.jsonl")[0]["rows"]
        for layer in (1, 2):
            out.append(row_record(root, role, layer, rank, ref if layer == 1 else None))
    if len(list(cap.glob("*.pt"))) != 4 * (2 if role == "control" else 1):
        raise ValueError("unexpected private file inventory")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("mtp", type=Path, nargs="?")
    a = p.parse_args()
    left = qualify(a.control, "control")
    if a.mtp:
        right = qualify(a.mtp, "mtp")
        for l, r in zip(left, right, strict=True):
            equal = all(l[k] == r[k] for k in ("history", "current", "weight"))
            if l["layer"] == 1 and (
                not equal or l["output_parts"] == r["output_parts"]
            ):
                raise ValueError("authenticated layer-one witness disappeared")
            l.update(
                same_inputs=equal,
                same_outputs=l["output_parts"] == r["output_parts"],
                interpretation="matched live inputs"
                if equal
                else "different upstream trajectory; native within-role replay only",
            )
    print(json.dumps(left, indent=2))
