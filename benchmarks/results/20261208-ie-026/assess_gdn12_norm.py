"""Authenticate and grade the private checkpoint-53 gated-normalization frames."""

import argparse
import json
import os
from pathlib import Path

from safetensors import safe_open
import torch

from replay_qkvz_family import sha, differing


def grade(observer, checkpoint, *, fixture=None):
    key = "model.language_model.layers.12.linear_attn.norm.weight"
    weight_map = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(checkpoint / weight_map[key], framework="pt", device="cpu") as source:
        weight = source.get_tensor(key)
    report = []
    for rank in (0, 1):
        baseline = None
        placements = []
        for path in sorted(observer.glob(f"gdn12-norm-rank-{rank}-step-*.pt")):
            if path.is_symlink() or path.stat().st_mode & 0o077 or path.stat().st_size > 256 * 1024:
                raise ValueError("invalid private gated-normalization frame")
            suffix = path.stem.removeprefix("gdn12-norm-") + ".json"
            meta = json.loads(path.with_suffix(".json").read_text())
            trace = json.loads((observer / f"target-layer-{suffix}").read_text())
            packet = json.loads((observer / f"packet-{suffix}").read_text())
            slot = meta["slot"]
            start, stop = packet["query_starts"][slot:slot + 2]
            rows = packet["real_rows"]
            if (meta["layer"] != 12 or meta["rank"] != rank or trace["rank"] != rank
                    or meta["step"] != trace["step"] or packet["step"] != trace["step"]
                    or packet["computed_tokens_host"][slot] != 53 or trace["slot"] != slot
                    or trace["owner"] != meta["owner"] or packet["owners"][slot] != meta["owner"]
                    or stop - start != 4 or meta["weight_sha256"] != sha(weight)):
                raise ValueError("gated normalization frame failed checkpoint or placement verification")
            frame = torch.load(path, weights_only=True, map_location="cpu")
            x, z, stock = (frame[name] for name in ("x", "z", "stock"))
            for tensor, site, field in ((x, "recurrent", "input_dtype"), (z, "z", "gate_dtype"),
                                        (stock, "normalized", "output_dtype")):
                if (str(tensor.dtype) != meta[field] or list(tensor.shape) != [4, *meta["shape"][1:]]
                        or tensor.shape[-1] != weight.numel()
                        or [sha(row) for row in tensor] != trace["sites"][f"gdn12.{site}"]):
                    raise ValueError(f"gated normalization {site} disagrees with the trace")
            if meta["activation"] not in ("silu", "swish", "sigmoid") or not meta["epsilon"] > 0:
                raise ValueError("unexpected normalization formula")
            a, b = x.double(), z.double()
            gate = b.sigmoid() if meta["activation"] == "sigmoid" else torch.nn.functional.silu(b)
            exact = ((a / (a.square().mean(dim=-1, keepdim=True) + meta["epsilon"]).sqrt())
                     * weight.double() * gate).to(stock.dtype)
            if baseline is None:
                baseline = x, z, stock, exact
            if any(differing(left, right) for left, right in zip((x, z, exact),
                                                                (baseline[0], baseline[1], baseline[3]))):
                raise ValueError("focal operands or CPU reference differ across placements")
            if fixture is not None:
                key = (rank, rows, start)
                tensors = (torch.cat((x.flatten(1), z.flatten(1)), dim=-1),
                           stock.flatten(1).clone(), exact.flatten(1).clone())
                previous = fixture.setdefault(key, tensors)
                if any(differing(a, b) for a, b in zip(previous, tensors, strict=True)):
                    raise ValueError("normalization repeats disagree")
            placements.append((rows, start))
            report.append({
                "rank": rank, "step": meta["step"], "rows": rows, "start": start,
                "row_words_vs_solo": [differing(a, b) for a, b in zip(stock, baseline[2], strict=True)],
                "row_words_vs_reference": [differing(a, b) for a, b in zip(stock, exact, strict=True)],
                "reference_sha256": sha(exact), "forward_method": meta["forward_method"],
            })
        if sorted(placements) != [(4, 0), (4, 0), (8, 0), (8, 4)]:
            raise ValueError(f"incomplete normalization witness for rank {rank}")
    return {"checkpoint_weight_sha256": sha(weight), "placements": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observer", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    fixture = {} if args.fixture else None
    result = grade(args.observer, args.checkpoint, fixture=fixture)
    if fixture is not None:
        fd = os.open(args.fixture, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            torch.save(fixture, stream)
    print(json.dumps(result, indent=2, sort_keys=True))
