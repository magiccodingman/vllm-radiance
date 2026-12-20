"""Bind the held-out normalization, convolution and recurrence to frozen traces."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import stat

import torch

from assess_qwen38_conv_arithmetic import compare, digest, load as load_conv
from assess_qwen38_decoder_prefix import normalized_frame, read_frames
from assess_qwen38_holdout_decoder import require
from assess_qwen38_holdout_gdn0 import rows, selected_sites
from assess_qwen38_holdout_recurrent import load


def norm(root, role, rank, layer=5):
    packet = [12] if role == "control" else [12, 13, 14, 15]
    path = root / "capture" / role / f"norm12-l{layer}-rank{rank}.pt"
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
    site = selected_sites(rows(root, role, rank, layer=layer)[1], 12)
    require(frame["layers"][layer - 1] == [digest(v[key][0]) for key in ("hidden", "residual")]
            and site["input"] == [digest(v["normalized"][0])], "norm tensors do not bind the live boundaries")
    return record, sha256(path.read_bytes()).hexdigest()


def grade(root, serial, verifier, *, layer=5):
    require((root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists(), "guarded layer-five run failed")
    restored = json.loads((root / "restored-stream.json").read_text())
    require(restored["done"] and restored["finish_events"] == 1 and restored["content_chunks"] > 0,
            "endpoint restoration failed")
    report = []
    for rank in (0, 1):
        for role, frozen in (("control", serial), ("mtp", verifier)):
            names = (f"rank{rank}.jsonl", f"layers-rank{rank}.jsonl", f"gdn{layer}-rank{rank}.jsonl")
            if layer == 8 and role == "mtp":
                # The frozen verifier did not observe this GDN site. Authenticate
                # the new private data against its new site trace below.
                names = names[:2]
            paths = [Path(f"{role}.json"), *(Path("capture") / role / name for name in names)]
            require(all((root / file).read_bytes() == (frozen / file).read_bytes() for file in paths),
                    f"{role} observer fidelity changed on rank {rank}")
        a, b = [norm(root, role, rank, layer) for role in ("control", "mtp")]
        left, right = [frame["operands"] for frame, _ in (a, b)]
        norm_inputs_exact = (
            a[0]["eps"] > 0 and a[0]["eps"] == b[0]["eps"]
            and all(digest(left[key][0]) == digest(right[key][0]) for key in ("hidden", "residual"))
            and digest(left["weight"]) == digest(right["weight"])
        )
        differences = {key: int((left[key][0].view(torch.int16) != right[key][0].view(torch.int16)).sum())
                       for key in ("normalized", "added")}
        if layer == 5:
            require(norm_inputs_exact and differences["normalized"] > 0,
                    "layer-five normalization witness did not reproduce")
        (left_entry, left_out), (right_entry, right_out) = (
            load_conv(root, role, rank, 12, layer=layer) for role in ("control", "mtp")
        )
        conv_inputs = {
            key: (None if left_entry[key] is None else digest(left_entry[key]))
                 == (None if right_entry[key] is None else digest(right_entry[key]))
            for key in ("current", "history", "weight", "bias")
        }
        conv = compare(root, rank, 12, layer=layer) if all(conv_inputs.values()) else {
            "rank": rank, "position": 12,
            "native_different_words": int((left_out.view(torch.int16) != right_out.view(torch.int16)).sum()),
        }
        if layer != 5:
            conv["operands_exact"] = conv_inputs
        conv["captures"] = {
            role: sha256((root / "capture" / role / f"conv-rank{rank}-pos12.pt").read_bytes()).hexdigest()
            for role in ("control", "mtp")
        }
        load(root, root, "mtp", rank, layer=layer)
        path = root / "capture" / "mtp" / f"rec12-mtp-rank{rank}.pt"
        report.append(dict(rank=rank, normalization_differences=differences,
                           normalization_capture={"control": a[1], "mtp": b[1]},
                           convolution=conv, verifier_recurrence_capture=sha256(path.read_bytes()).hexdigest()))
        if layer != 5:
            report[-1]["normalization_inputs_exact"] = norm_inputs_exact
    return dict(run=root.name, serial=serial.name, verifier=verifier.name, frozen_trace_exact=True,
                layer=layer, position=12, restored_stream=restored, ranks=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "serial", "verifier"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer", type=int, choices=(5, 8), default=5)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
