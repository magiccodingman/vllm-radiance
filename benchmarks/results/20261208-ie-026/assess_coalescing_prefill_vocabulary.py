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


def assess(run, frozen, exact, receipt, *, live=False):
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

    receipts = tuple(
        f"prefill-{'qsa' if layer % 4 == 3 else 'gdn'}{layer}-causal-rank-{rank}-step-{step:03}.json"
        for layer in range(40) for rank in (0, 1) for step in steps
    )
    for name in receipts:
        before, after = (json.loads((archive / name).read_text()) for archive in (prior, current))
        before.pop("gpu_ms", None)
        after.pop("gpu_ms", None)
        if before != after:
            raise ValueError(f"earlier projection receipt changed: {name}")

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
        live_receipts = json.loads((current / f"prefill-vocabulary-causal-rank-{rank}.json").read_text()) if live else {}
        cells = {}
        for step in steps:
            hidden, logits = local["frames"][step]
            if (hidden.shape != (2048,) or logits.shape != (124160,)
                    or hidden.dtype != torch.bfloat16 or logits.dtype != torch.bfloat16):
                raise ValueError("bad rank-local vocabulary layout")
            if (not torch.equal(bits(stock[step][0]), bits(frozen_stock[step][0]))
                    or fingerprint(hidden) != receipt["input_sha256"]
                    or not torch.equal(bits(logits), bits(frozen_stock[step][1][start:end]))):
                raise ValueError("local vocabulary evidence disagrees with the frozen raw score")
            expected = reference if live else frozen_stock[step][1]
            if not torch.equal(bits(stock[step][1]), bits(expected)):
                raise ValueError("unexpected gathered vocabulary scores")
            if live:
                event = live_receipts[str(step)]
                if (event["rank"] != rank or event["step"] != step or not event["peers_exact"]
                        or event["owners"] != (1 if step in (3, 21) else 2)
                        or event["input_sha256"] != receipt["input_sha256"]
                        or event["weight_sha256"] != shard["weight_sha256"]
                        or event["stock_sha256"] != fingerprint(logits)
                        or event["effective_sha256"] != fingerprint(reference[start:end])
                        or not 0 < event["metrics"]["max_declared_tile_workspace_bytes"] <= 64 * 1024**2):
                    raise ValueError("live vocabulary receipt failed authentication")
            cells[step] = dict(
                stock_sha256=fingerprint(logits),
                diff_vs_solo=int((logits.view(torch.int16) != local["frames"][3][1].view(torch.int16)).sum()),
                diff_vs_independent=int((logits.view(torch.int16) != reference[start:end].view(torch.int16)).sum()),
            )
        results[rank] = dict(weight_sha256=local["weight_sha256"], frames=cells)
        if live:
            results[rank]["live_receipts"] = live_receipts

    result = dict(run=run.name, frozen=frozen.name, observer_off_exact=True, decoder_census_exact=True,
                  local_matches_frozen_stock_slices=True, original_projection_receipts_exact=len(receipts), ranks=results)
    if live:
        observed, prior_wire = (json.loads((root / "panel-1/on.json").read_text()) for root in (run, frozen))
        current_positions, prior_positions = (
            json.loads((root / "panel-1/on-positions.json").read_text()) for root in (run, frozen)
        )
        result.update(gathered_scores_match_independent_reference=True,
                      focal_wire_comparisons={placement: values["csharp-coalesce"]
                                              for placement, values in observed["comparisons"].items()},
                      repeat_solo_wire_exact=observed["stable_solo"],
                      peer_wire_exact=all(
                          observed["cases"][placement]["fields"]["csharp-checked"] ==
                          prior_wire["cases"][placement]["fields"]["csharp-checked"]
                          and current_positions[placement]["csharp-checked"] ==
                          prior_positions[placement]["csharp-checked"]
                          for placement in ("paired_first", "paired_reversed")
                      ))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "frozen", "reference", "receipt"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, args.reference, json.loads(args.receipt.read_text()),
                            live=args.live), indent=2))
