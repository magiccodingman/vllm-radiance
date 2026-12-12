"""Bind private position-15 raw operands to the independently qualified role and rank."""

import argparse
import hashlib
import json
from pathlib import Path
from assess_qwen38_position15 import read, verify
from assess_qwen38_conv_arithmetic import compare_operands, digest, load_frame


ROLE = {
    "control": (
        "ie026-qwen38-pos15-control-final-XowVlqlt",
        "c0f4a757715eba6865bfce49a1fdfdefc60114524098530b6b45eede3919477b",
    ),
    "mtp": (
        "ie026-qwen38-first-on-b-KtslkZwK",
        "d7cb7e6ff1f75def7bdd95c8bae70af526e0b5a006a3ba8d006598548367609d",
    ),
}


def assess(mode, root):
    old, collector = ROLE[mode]
    if (
        hashlib.sha256((root / "target/ie026_gdn_boundary.py").read_bytes()).hexdigest()
        != collector
    ):
        raise ValueError("unexpected raw collector")
    verify(root, mode, first_on=(mode == "mtp"))
    capture = root / "capture" / mode
    historical = root.parent / old / "capture" / mode
    receipts = []
    paths = set()
    for rank in (0, 1):
        for prefix in ("rank", "gdn0-rank", "layers-rank"):
            name = f"{prefix}{rank}.jsonl"
            if read(capture / name) != read(historical / name):
                raise ValueError(f"historical numerical transcript changed on {name}")
        frames = [
            f
            for f in read(historical / f"gdn0-rank{rank}.jsonl")
            if 15 in f["positions"]
        ]
        if len(frames) != (2 if mode == "control" else 1):
            raise ValueError("wrong count of independent raw observations")
        observations = []
        for ordinal, frame in enumerate(frames):
            suffix = ".repeat.pt" if ordinal else ".pt"
            path = capture / f"conv-rank{rank}-pos15{suffix}"
            paths.add(path)
            x, y = load_frame(path, frame, rank, 15, frame["positions"].index(15))
            n = x["current"].numel()
            if not (
                0 < n <= 16384
                and x["current"].shape == (n,)
                and x["history"].shape == (n, 3)
                and x["weight"].shape == (n, 4)
                and y.numel() == n
                and x["accepted"] == 1
                and x["verifier_offset"] == int(mode == "mtp")
                and x["storage_shape"][-2:] == (n, 6 if mode == "mtp" else 3)
            ):
                raise ValueError("raw role geometry mismatch")
            observations.append(
                {
                    k: digest(v) if v is not None else None
                    for k, v in [
                        ("current", x["current"]),
                        ("history", x["history"]),
                        ("weight", x["weight"]),
                        ("bias", x["bias"]),
                        ("native_qkv", y),
                    ]
                }
            )
        if any(x != observations[0] for x in observations):
            raise ValueError("repeated target raw capture differs")
        receipts.append(observations[0])
    if set(capture.glob("*.pt")) != paths:
        raise ValueError("unexpected raw payloads in role directory")
    return receipts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("mtp", type=Path, nargs="?")
    args = parser.parse_args()
    entries = assess("control", args.control)
    report = {"control": entries}
    if args.mtp:
        mtp = assess("mtp", args.mtp)
        if any(
            left[k] != right[k]
            for left, right in zip(entries, mtp, strict=True)
            for k in ("current", "history", "weight", "bias")
        ):
            raise ValueError("target/verifier consumed operands differ")
        report["mtp"] = mtp
        report["cpu_arithmetic"] = []
        for rank in (0, 1):
            loaded = []
            for root, role in ((args.control, "control"), (args.mtp, "mtp")):
                capture = root / "capture" / role
                frame = next(
                    f for f in read(capture / f"gdn0-rank{rank}.jsonl")
                    if 15 in f["positions"]
                )
                loaded.extend(load_frame(
                    capture / f"conv-rank{rank}-pos15.pt",
                    frame, rank, 15, frame["positions"].index(15),
                ))
            report["cpu_arithmetic"].append(compare_operands(*loaded, rank, 15))
    print(json.dumps(report, indent=2))
