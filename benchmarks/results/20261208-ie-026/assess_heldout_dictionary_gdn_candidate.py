"""Check the sealed causal GDN intervention without assuming raw-logit parity."""

import argparse
import hashlib
import json
from pathlib import Path

from assess_heldout_dictionary_gdn import COALESCING_PLACEMENTS, PLACEMENTS, inspect_case
from assess_successor_stock_holdout import BLOCK_ZERO_SITES, read


def fingerprint(root, rank, step, slot, site):
    path = root / f"heldout-{site}-rank-{rank}-step-{step:03}.json"
    item = read(path)
    hashes = item["sha256"]
    if len(hashes) != 4 or item != dict(rank=rank, step=step, slot=slot, site=site, sha256=hashes):
        raise ValueError(f"invalid {site} receipt")
    return hashes


def assess(root, stock, arithmetic, *, placements=PLACEMENTS, coalescing=False, state_layer=0):
    stream = read(root / "restored-stream.json")
    if not (stream["done"] and stream["content_chunks"] and stream["finish_events"]):
        raise ValueError("restored endpoint stream is missing")
    for wave in ("off-before", "off-after"):
        path = f"panel-1/{wave}-positions.json"
        if (root / path).read_bytes() != (stock / path).read_bytes():
            raise ValueError("causal GDN probe changed observer-off wire")
    observer = root / "panel-1/observer"
    baseline = read(arithmetic)["block_zero_gdn"]
    result = {}
    state_reads = {}
    first_position = 32 if coalescing else 46
    for rank in (0, 1):
        mask = list(range(4)) if coalescing else ([0, 3] if rank == 0 else [])
        if mask:
            prefix = f"gdn0-exact-rank-{rank}" if coalescing else "gdn0-exact"
            manifest = read(observer / f"{prefix}.manifest")
            raw = (observer / f"{prefix}.raw").read_bytes()
            if len(raw) != 4 * 4096 or hashlib.sha256(raw).hexdigest() != manifest["exact_sha256"]:
                raise ValueError("reference rows lost authenticity")
            exact_rows = {
                row: hashlib.sha256(raw[row * 4096:(row + 1) * 4096]).hexdigest()
                for row in mask
            }
        frames = []
        state_reads[rank] = []
        for layout, control in zip(placements, baseline[str(rank)], strict=True):
            step, slot, rows = layout
            frame = inspect_case(observer, rank, *layout, state_layer=state_layer)
            if state_layer != 0:
                if frame["state"] is None:
                    raise ValueError("missing native state read for selected layer")
                state_reads[rank].append(dict(step=step, state=frame["state"]))
            if (frame["opening"] != control["opening"]
                    or (state_layer == 0 and frame["state"] != control["state"])):
                raise ValueError("causal probe altered focal admission or native state read")
            if any(value != control["sites"][site] for site, value in frame["sites"].items()
                   if site != "projection_out"):
                raise ValueError("causal probe changed a pre-output GDN boundary")
            stock_local = fingerprint(observer, rank, step, slot, "gdn0.out_local")
            expected = control["projection_receipts"]["out_local"].copy()
            if stock_local != expected:
                raise ValueError("stock output projection changed")
            if mask:
                name = (f"coalescing-gdn-causal-rank-{rank}-step-{step:03}.json" if coalescing
                        else f"dictionary-gdn-causal-step-{step:03}.json")
                receipt = read(observer / name)
                independently_certified = control["independent_projection"]["exact_sha256"]
                if (receipt["rank"], receipt["step"], receipt["slot"], receipt["rows"],
                        receipt["positions"], receipt["exact_sha256"], receipt["unchanged_rows_exact"]) != (
                        rank, step, slot, rows, [first_position + row for row in mask], independently_certified, True):
                    raise ValueError("causal replay lost its independent certificate")
                for row, digest in exact_rows.items():
                    expected[row] = digest
            if fingerprint(observer, rank, step, slot, "gdn0.out_effective_local") != expected:
                raise ValueError("effective output projection did not preserve the certified row mask")
            reduced = fingerprint(observer, rank, step, slot, "gdn0.out_reduced")
            if reduced != frame["sites"]["projection_out"]:
                raise ValueError("reduced output disagrees with the GDN return")
            exits = [fingerprint(observer, rank, step, slot, f"exit.{layer:02d}.block") for layer in range(40)]
            packet = read(observer / f"packet-rank-{rank}-step-{step:03}.json")
            logits = read(observer / f"target-verifier-rank-{rank}-step-{step:03}.json")
            if logits["slot"] != slot or logits["owner"] != packet["owners"][slot]:
                raise ValueError("raw verifier result changed focal ownership")
            boundaries = {site: fingerprint(observer, rank, step, slot, f"successor.layer0.{site}")
                          for site in BLOCK_ZERO_SITES}
            frames.append((step, rows, slot, reduced, exits, logits, boundaries))
        _, _, _, solo_reduced, solo_exits, solo_logits, solo_boundaries = frames[0]
        result[rank] = []
        for step, rows, slot, reduced, exits, logits, boundaries in frames[1:]:
            changed = {layer: [first_position + i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b]
                       for layer, (left, right) in enumerate(zip(solo_exits, exits, strict=True)) if left != right}
            changed_boundaries = [
                dict(site=site, positions=[first_position + i for i, (a, b) in enumerate(
                    zip(solo_boundaries[site], boundaries[site], strict=True)
                ) if a != b])
                for site in BLOCK_ZERO_SITES if solo_boundaries[site] != boundaries[site]
            ]
            result[rank].append(dict(
                step=step, rows=rows, slot=slot, reduced_exact=reduced == solo_reduced,
                first_unequal_exit=next(iter(changed.items()), None), unequal_exits=changed,
                block_zero_boundary_differences=changed_boundaries,
                raw_target_logits_exact=logits["hashes"]["target_logits"] == solo_logits["hashes"]["target_logits"],
                accepted_wire_exact=all(logits[key] == solo_logits[key]
                                        for key in ("accepted_wire_hmac", "sampled_count", "rejected_count")),
            ))
    report = dict(ranks=result, observer_off_positions_exact=True, restored_stream=stream)
    if state_layer != 0:
        report["native_state_reads"] = state_reads
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "arithmetic"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--coalescing", action="store_true")
    args = parser.parse_args()
    placements = COALESCING_PLACEMENTS if args.coalescing else PLACEMENTS
    print(json.dumps(assess(args.root, args.stock, args.arithmetic,
                            placements=placements, coalescing=args.coalescing), indent=2))
