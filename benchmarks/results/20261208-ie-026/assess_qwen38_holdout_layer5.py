"""Bind the held-out normalization, convolution and recurrence to frozen traces."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import stat

import torch

from assess_qwen38_conv_arithmetic import compare, digest
from assess_qwen38_decoder_prefix import normalized_frame, read_frames
from assess_qwen38_holdout_decoder import require
from assess_qwen38_holdout_gdn0 import rows, selected_sites
from assess_qwen38_holdout_recurrent import load


def norm(root, role, rank):
    packet = [12] if role == "control" else [12, 13, 14, 15]
    path = root / "capture" / role / f"norm12-l5-rank{rank}.pt"
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and not info.st_mode & 0o077
            and 0 < info.st_size <= 1024**2, "invalid private normalization capture")
    record = torch.load(path, weights_only=True, map_location="cpu")
    require((record["rank"], record["role"], record["packet"]) == (rank, role, packet),
            "wrong input normalization witness")
    v = record["operands"]
    require(set(v) == {"hidden", "residual", "weight", "normalized", "added"}
            and all(t.dtype == torch.bfloat16 and t.isfinite().all() for t in v.values())
            and v["weight"].ndim == 1 and 0 < v["weight"].numel() <= 16384
            and all(v[key].shape == (len(packet), v["weight"].numel()) for key in v if key != "weight"),
            "wrong input normalization tensor descriptor")
    frame = normalized_frame(read_frames(root, role, rank)[1], 12)
    site = selected_sites(rows(root, role, rank, layer=5)[1], 12)
    require(frame["layers"][4] == [digest(v[key][0]) for key in ("hidden", "residual")]
            and site["input"] == [digest(v["normalized"][0])], "norm tensors do not bind the live boundaries")
    return record, sha256(path.read_bytes()).hexdigest()


def grade(root, serial, verifier):
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists(), "guarded layer-five run failed")
    restored = json.loads((root / "restored-stream.json").read_text())
    require(restored["done"] and restored["finish_events"] == 1 and restored["content_chunks"] > 0,
            "endpoint restoration failed")
    report = []
    for rank in (0, 1):
        for role, frozen in (("control", serial), ("mtp", verifier)):
            names = (f"rank{rank}.jsonl", f"layers-rank{rank}.jsonl", f"gdn5-rank{rank}.jsonl")
            paths = [Path(f"{role}.json"), *(Path("capture") / role / name for name in names)]
            require(all((root / file).read_bytes() == (frozen / file).read_bytes() for file in paths),
                    f"{role} observer fidelity changed on rank {rank}")
        a, b = [norm(root, role, rank) for role in ("control", "mtp")]
        left, right = [frame["operands"] for frame, _ in (a, b)]
        require(a[0]["eps"] > 0 and a[0]["eps"] == b[0]["eps"]
                and all(digest(left[key][0]) == digest(right[key][0]) for key in ("hidden", "residual"))
                and digest(left["weight"]) == digest(right["weight"]), "norm inputs differ")
        differences = {key: int((left[key][0].view(torch.int16) != right[key][0].view(torch.int16)).sum())
                       for key in ("normalized", "added")}
        require(differences["normalized"] > 0, "no reproduced normalization discrepancy")
        conv = compare(root, rank, 12, layer=5)
        conv["captures"] = {
            role: sha256((root / "capture" / role / f"conv-rank{rank}-pos12.pt").read_bytes()).hexdigest()
            for role in ("control", "mtp")
        }
        load(root, verifier, "mtp", rank, layer=5)
        path = root / "capture" / "mtp" / f"rec12-mtp-rank{rank}.pt"
        report.append(dict(rank=rank, normalization_differences=differences,
                           normalization_capture={"control": a[1], "mtp": b[1]},
                           convolution=conv, verifier_recurrence_capture=sha256(path.read_bytes()).hexdigest()))
    return dict(run=root.name, serial=serial.name, verifier=verifier.name, frozen_trace_exact=True,
                layer=5, position=12, restored_stream=restored, ranks=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "serial", "verifier"):
        parser.add_argument(name, type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
