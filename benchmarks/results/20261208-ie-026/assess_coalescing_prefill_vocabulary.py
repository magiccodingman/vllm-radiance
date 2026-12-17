"""Authenticate the prefill vocabulary head against frozen raw scores and checkpoint weights."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import torch

from assess_grouped_hc_down_exact import private_bytes


def load_capture(path):
    return torch.load(BytesIO(private_bytes(path, 5 * 1024**2)),
                      map_location="cpu", weights_only=True)


def bits(tensor):
    return tensor.contiguous().view(torch.uint8)


def fingerprint(tensor):
    return hashlib.sha256(bits(tensor).numpy()).hexdigest()


def assess(run, frozen, exact, receipt):
    current, prior = (root / "observer/panel-1" for root in (run, frozen))
    steps = (3, 6, 12, 21)
    for wave in ("off-before", "off-after"):
        for suffix in (".json", "-positions.json"):
            name = f"{wave}{suffix}"
            if (run / "panel-1" / name).read_bytes() != (frozen / "panel-1" / name).read_bytes():
                raise ValueError(f"observer-off control changed: {name}")
    if exact.stat().st_size != 248320 * 2:
        raise ValueError("independent vocabulary row has an unexpected byte count")
    reference = torch.frombuffer(bytearray(exact.read_bytes()), dtype=torch.bfloat16)
    if fingerprint(reference) != receipt["output_sha256"]:
        raise ValueError("independent vocabulary row digest mismatch")

    results = {}
    for rank in (0, 1):
        census = f"prefill-decoder-census-rank-{rank}.json"
        if (current / census).read_bytes() != (prior / census).read_bytes():
            raise ValueError("decoder census changed under the local observer")
        name = f"prefill-scores-rank-{rank}.pt"
        stock, frozen_stock = (load_capture(archive / name) for archive in (current, prior))
        local = load_capture(current / f"prefill-local-scores-rank-{rank}.pt")
        shard = receipt["checkpoint_shards"][rank]
        if local["weight_sha256"] != shard["weight_sha256"]:
            raise ValueError(f"runtime vocabulary shard differs from checkpoint on rank {rank}")
        if set(stock) != set(steps) or set(frozen_stock) != set(steps) or set(local["frames"]) != set(steps):
            raise ValueError("capture was missing a frozen placement")
        start, end = 124160 * rank, 124160 * (rank + 1)
        cells = {}
        for step in steps:
            hidden, logits = local["frames"][step]
            if (hidden.shape != (2048,) or logits.shape != (124160,)
                    or hidden.dtype != torch.bfloat16 or logits.dtype != torch.bfloat16):
                raise ValueError("bad rank-local vocabulary layout")
            if (not all(torch.equal(bits(a), bits(b)) for a, b in zip(stock[step], frozen_stock[step], strict=True))
                    or fingerprint(hidden) != receipt["input_sha256"]
                    or not torch.equal(bits(logits), bits(stock[step][1][start:end]))):
                raise ValueError("local vocabulary evidence disagrees with the frozen raw score")
            cells[step] = dict(
                stock_sha256=fingerprint(logits),
                diff_vs_solo=int((logits.view(torch.int16) != local["frames"][3][1].view(torch.int16)).sum()),
                diff_vs_independent=int((logits.view(torch.int16) != reference[start:end].view(torch.int16)).sum()),
            )
        results[rank] = dict(weight_sha256=local["weight_sha256"], frames=cells)
    return dict(run=run.name, frozen=frozen.name, observer_off_exact=True, decoder_census_exact=True,
                local_matches_gathered_slices=True, ranks=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "frozen", "reference", "receipt"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, args.reference, json.loads(args.receipt.read_text())), indent=2))
