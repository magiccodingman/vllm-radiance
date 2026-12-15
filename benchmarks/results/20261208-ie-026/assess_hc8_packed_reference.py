"""Grade private checkpoint-53 packed HC down operands for both TP ranks."""

import argparse
from hashlib import sha256
import os
import json
from pathlib import Path

import torch

from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
from replay_qwen4_hc_projection import digest, load_weight


def grade(observer, checkpoint, *, fixture=None, stock_control=False):
    weight, components = load_weight(checkpoint, layer=8, branch="attn")
    weight_sha = digest(weight)
    weight_words = weight.view(torch.uint16).numpy()
    report = []
    replay = {}
    for rank in (0, 1):
        solo_input = solo_stock = None
        for rows, start in ((4, 0), (8, 0), (8, 4)):
            path, = observer.rglob(f"hc8-down-rank-{rank}-m{rows}-start{start}.pt")
            if path.stat().st_mode & 0o077 or path.stat().st_size > 200_000:
                raise ValueError("unexpected private frame permissions or size")
            meta = json.loads(path.with_suffix(".json").read_text())
            if (meta["rank"], meta["rows"], meta["focal_start"], meta["weight_sha256"],
                    meta["weight_shape"], meta["weight_stride"]) != (
                    rank, rows, start, weight_sha, [272, 8192], [8192, 1]):
                raise ValueError("runtime weight or placement does not match the checkpoint")
            frame = torch.load(path, map_location="cpu", weights_only=True)
            for name, width in (("input", 8192), ("stock", 272)):
                value = frame[name]
                if (value.shape != (rows, width) or value.dtype != torch.bfloat16
                        or digest(value) != meta[f"{name}_sha256"]):
                    raise ValueError(f"invalid {name} evidence")
            inputs = frame["input"][start:start + 4].view(torch.uint16).numpy()
            stock = frame["stock"][start:start + 4].view(torch.uint16).numpy()
            if solo_input is None:
                solo_input, solo_stock = inputs, stock
                offset, exact, repairs = next(certified_tiles(inputs, weight_words))
                if offset != 0 or exact.shape != stock.shape:
                    raise ValueError("incomplete reference")
                for row, col in ((0, 213), (1, 236), (2, 256), (3, 271)):
                    if exact_dot_bf16(inputs[row].tolist(), weight_words[col].tolist()) != exact[row, col]:
                        raise ValueError("integer reference disagrees with certificate")
            if (inputs != solo_input).any():
                raise ValueError("focal operands differ across placements")
            if (stock[:, 256:] != exact[:, 256:]).any() or (rows == 4 and (stock != exact).any()):
                raise ValueError("out-of-scope differences in the stock capture")
            focal = slice(start, start + 4)
            stock_down = frame["stock"][focal, :256].contiguous()
            replacement = stock_down if stock_control else torch.from_numpy(
                exact[:, :256].copy()
            ).view(torch.bfloat16)
            replay[rank, rows, start] = (
                frame["input"][focal].clone(), stock_down, replacement,
            )
            report.append({
                "rank": rank, "rows": rows, "focal_start": start,
                "focal_input_sha256": digest(frame["input"][start:start + 4]),
                "rounding_fallbacks": repairs,
                "parts": {
                    part: {
                        "vs_exact": int((stock[:, span] != exact[:, span]).sum()),
                        "vs_stock_m4": int((stock[:, span] != solo_stock[:, span]).sum()),
                    }
                    for part, span in (("down", slice(256)), ("injection", slice(256, 260)),
                                       ("padding", slice(260, 272)))
                },
            })
    result = {"checkpoint_component_sha256": components, "packed_weight_sha256": weight_sha,
              "placements": report}
    if fixture is not None:
        with os.fdopen(os.open(fixture, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            torch.save(replay, stream)
        result["fixture_sha256"] = sha256(fixture.read_bytes()).hexdigest()
        result["stock_control"] = stock_control
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observer", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--stock-control", action="store_true")
    args = parser.parse_args()
    print(json.dumps(grade(args.observer, args.checkpoint, fixture=args.fixture,
                           stock_control=args.stock_control), indent=2, sort_keys=True))
