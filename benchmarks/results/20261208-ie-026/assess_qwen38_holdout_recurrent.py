"""Authenticate and compare the live effective-entry recurrence witnesses."""

import argparse
import json
from pathlib import Path

import torch

from assess_qwen38_conv_arithmetic import digest
from assess_qwen38_gdn0 import rows
from assess_qwen38_holdout_decoder import require
from assess_qwen38_holdout_gdn0 import selected_sites


def load(root, reference, mode, rank, *, layer=0):
    folder, frozen = (p / "capture" / mode for p in (root, reference))
    for prefix in ("rank", "layers-rank", f"gdn{layer}-rank"):
        key = f"{prefix}{rank}.jsonl"
        require((folder / key).read_bytes() == (frozen / key).read_bytes(),
                f"{mode} rank {rank} frozen trace changed: {prefix}")
    path = folder / f"rec12-{mode}-rank{rank}.pt"
    require(not path.is_symlink() and not (path.stat().st_mode & 0o077)
            and 0 < path.stat().st_size <= 8 * 1024**2 + 65536, "unbounded private capture")
    capture = torch.load(path, weights_only=True, map_location="cpu")
    require((capture["mode"], capture["rank"], capture["position"]) == (mode, rank, 12),
            "recurrence file identity changed")
    frame = rows(root, mode, rank, layer=layer)[1]
    site = "native_serial" if mode == "control" else "r4d_verifier"
    values = capture["values"]
    entry = frame["states"][site]
    require(digest(values["entry_state"]) == entry["recurrent_slots"][0],
            "captured state differs from the effective entry")
    require(len(capture["slots"]) == (1 if mode == "control" else 4)
            and len(set(capture["slots"])) == len(capture["slots"])
            and all(slot > 0 for slot in capture["slots"]), "recurrent slot ownership changed")
    if mode == "mtp":
        require(entry["accepted"] == [1], "wrong verifier entry column")
    stages = selected_sites(frame, 12)
    output = values["native_output"][0]
    require([digest(output)] == stages["core"], "native recurrence output fingerprint changed")
    if mode == "mtp":
        parts = [values[name][0].reshape(-1) for name in ("q", "k", "v")]
        require([digest(part) for part in parts] == stages["convolution_split"],
                "native convolution payload changed")
    else:
        require([digest(values["packed"][0])] == stages["convolution"],
                "repaired serial convolution payload changed")
    return values


def compare(control, mtp):
    packed = torch.cat([mtp[k][0].reshape(-1) for k in ("q", "k", "v")])
    operands = {"packed_qkv": digest(control["packed"][0].reshape(-1)) == digest(packed)}
    for key in ("a", "b", "A_log", "entry_state"):
        a, b = control[key], mtp[key]
        operands[key] = digest(a[0] if key in ("a", "b") else a) == digest(
            b[0] if key in ("a", "b") else b)
    serial_bias, grouped_bias = control["dt_bias"], mtp["dt_bias"]
    require(serial_bias.shape == grouped_bias.shape == (24,)
            and serial_bias.dtype == torch.bfloat16 and grouped_bias.dtype == torch.float32,
            "unexpected dt_bias storage descriptor")
    operands["dt_bias"] = digest(serial_bias.float()) == digest(grouped_bias)
    result = {"operands_exact": operands,
              "dt_bias_storage": {"serial": str(serial_bias.dtype), "mtp": str(grouped_bias.dtype)}}
    for key in ("native_output", "next_state"):
        a, b = control[key], mtp[key]
        if key == "native_output":
            a, b = a[0], b[0]
        a, b = a.reshape(-1), b.reshape(-1)
        require(a.dtype == b.dtype and a.shape == b.shape and a.element_size() in (2, 4),
                f"mismatched {key} descriptor")
        words = torch.int16 if a.element_size() == 2 else torch.int32
        result[key] = {"words": a.numel(), "unequal_words": int((a.view(words) != b.view(words)).sum()),
                       "max_abs": float((a.double() - b.double()).abs().max())}
    return result


def grade(root, serial, verifier, layer=0):
    require((root / "exit-status.txt").read_text().strip() == "0" and not (root / "watchdog-stop").exists(),
            "guarded capture failed")
    stream = json.loads((root / "restored-stream.json").read_bytes())
    require(stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
            "experimental endpoint did not restore")
    for mode, ref in (("control", serial), ("mtp", verifier)):
        require((root / f"{mode}.json").read_bytes() == (ref / f"{mode}.json").read_bytes(),
                f"{mode} wire changed")
    report = []
    for rank in (0, 1):
        control = load(root, serial, "control", rank, layer=layer)
        mtp = load(root, verifier, "mtp", rank, layer=layer)
        report.append({"rank": rank, **compare(control, mtp)})
    return {"run": root.name, "serial_reference": serial.name, "verifier_reference": verifier.name,
            "restored_stream": stream, "ranks": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "serial", "verifier"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer", type=int, choices=(0, 1), default=0)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
