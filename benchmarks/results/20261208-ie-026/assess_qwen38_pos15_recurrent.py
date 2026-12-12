"""Authenticate each role against its entire frozen worker history before cross-role comparisons."""

import argparse
import json
from pathlib import Path

import torch
from assess_qwen38_position15 import read
from assess_qwen38_conv_arithmetic import digest
from prepare_qwen38_position15_window import checksum

FROZEN = {
    "control": "ie026-q38-pos15-target-vgusG2Kn",
    "mtp": "ie026-qwen38-first-on-b-KtslkZwK",
}
MANIFEST = {
    "control": "8f0b85cedea633605f0601c2da874d1d3ce53cf2dc1eb5f0f00125499beeab8d",
    "mtp": "a68602aee68f18d35bc22384ef66faea4cb06cfca6755afe43f613c8e671db29",
}


def qualify(root, mode):
    old = root.parent / FROZEN[mode]
    folder = root / "capture" / mode
    stream = json.loads((root / "restored-stream.json").read_bytes())
    if (
        checksum(root / "target/inputs.sha256") != MANIFEST[mode]
        or (root / "exit-status.txt").read_text().strip() != "0"
        or (root / "watchdog-stop").exists()
        or not stream["done"]
        or stream["finish_events"] != 1
        or stream["content_chunks"] < 1
        or read(root / f"{mode}.json") != read(old / f"{mode}.json")
    ):
        raise ValueError("resource/restoration or historical wire gate failed")
    for ln in (root / "target/inputs.sha256").read_text().splitlines():
        sha, path = ln.split("  ", 1)
        if checksum(Path(path)) != sha:
            raise ValueError("sealed input drift")
    out = []
    for rank in (0, 1):
        for pre in ("rank", "layers-rank", "gdn0-rank"):
            name = f"{pre}{rank}.jsonl"
            if read(folder / name) != read(old / "capture" / mode / name):
                raise ValueError(f"native historical traces differ {name}")
        frames = [
            f
            for f in read(folder / f"gdn0-rank{rank}.jsonl")
            if 15 in f["positions"]
            and (mode == "mtp" or f["states"]["position15_convolution"]["apply"])
        ]
        suffixes = [".pt", ".repeat.pt"] if mode == "control" else [".pt"]
        receipts = []
        for frame, suffix in zip(frames, suffixes, strict=True):
            path = folder / f"rec15-{mode}-rank{rank}{suffix}"
            if (
                path.is_symlink()
                or path.stat().st_mode & 0o077
                or not 0 < path.stat().st_size <= 8 * 1024**2 + 65536
            ):
                raise ValueError("private capture outside bound")
            sample = torch.load(path, weights_only=True, map_location="cpu")
            if (sample["rank"], sample["mode"], sample["position"]) != (rank, mode, 15):
                raise ValueError("wrong retained rank or role")
            v = sample["values"]
            i = frame["positions"].index(15)
            if mode == "mtp":
                slots = sample["slots"]
                st = frame["states"]["r4d_verifier"]
                if (
                    len(slots) != 4
                    or len(set(slots)) != 4
                    or st["accepted"] != [1]
                    or digest(v["packet_entry"]) != st["recurrent_slots"][0]
                ):
                    raise ValueError("packet entry binding mismatch")
                blocks = [v[k][1] for k in ("q", "k", "v")]
                y = v["native_output"][1]
            else:
                if (
                    digest(v["entry_state"])
                    != frame["states"]["native_serial"]["recurrent_slots"][0]
                ):
                    raise ValueError("serial entry binding mismatch")
                blocks = v["packed"][0].split((1024, 1024, 3072))
                y = v["native_output"]
            if [digest(x) for x in blocks] != [
                x[i] for x in frame["rows"]["convolution_split"]
            ] or digest(y) != frame["rows"]["core"][0][i]:
                raise ValueError("native convolution/core custody failed")
            receipts.append({k: digest(t.reshape(-1)) for k, t in v.items()})
        if len(set(json.dumps(r, sort_keys=True) for r in receipts)) != 1:
            raise ValueError("repeat raw capture differs")
        out.append(receipts[0])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=FROZEN)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    print(json.dumps(qualify(a.root, a.mode), indent=2))
