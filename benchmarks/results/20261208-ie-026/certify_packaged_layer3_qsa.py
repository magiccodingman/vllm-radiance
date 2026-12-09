"""Bind layer-3 QSA operands and certify a direct-rounding focal reference."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path

import torch

from qsa_exact_operation_panel import bits, digest, load_panel, load_weight, row_digest
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection


GEOMETRY = {2718: 1294, 2725: 1301}


def make_manifest(captures):
    manifest = dict(layer=3, span=1424, ranks={}, private_fixtures=[])
    weights = set()
    for rank in (0, 1):
        rows = [json.loads(line) for line in (captures/f"layer3-operands-rank{rank}.jsonl").read_text().splitlines()]
        if [row["packed"] for row in rows] != list(GEOMETRY):
            raise ValueError("incomplete frozen packed placement pair")
        cells = {}
        for row in rows:
            m = row["packed"]
            if row["rank"] != rank or row["layer"] != 3 or row["span"] != 1424 or row["first"] != GEOMETRY[m]:
                raise ValueError("bad QSA layer-3 descriptor or placement")
            weights.add(row["weight"])
            cells[str(m)] = dict(first_row=row["first"], rows=row["rows"])
            path = captures / f"qsa-private-panel-rank{rank}-m{m}.pt"
            with path.open("rb") as stream:
                sha = file_digest(stream, "sha256").hexdigest()
            manifest["private_fixtures"].append(dict(rank=rank, packed=m, file_sha256=sha, size=path.stat().st_size))
        manifest["ranks"][str(rank)] = cells
    manifest["weight"], = weights
    return manifest


def certify(captures, checkpoint, output):
    manifest = make_manifest(captures)
    weight = load_weight(checkpoint, manifest)
    cache = {}
    saved = {}
    summary = {}
    for rank in (0, 1):
        panels = {}
        for packed in GEOMETRY:
            inputs, stock, focal = load_panel(captures, manifest, rank, packed)
            panels[packed] = (inputs[focal], stock)
        a, b = panels.values()
        if not torch.equal(bits(a[0]), bits(b[0])):
            raise ValueError("packed QSA inputs do not match across placements")
        key = row_digest(a[0])
        if key not in cache:
            cache[key] = certify_tiled_fp64_bf16_projection(a[0], weight)
        reference, proof = cache[key]
        offsets = torch.nonzero((bits(a[1]) != bits(b[1])).any(dim=1), as_tuple=False).flatten().tolist()
        saved[rank] = dict(offsets=offsets, common_input=a[0][offsets], canonical=reference[offsets],
                           stock={m:cell[1][offsets] for m, cell in panels.items()})
        summary[rank] = dict(differing_rows=len(offsets),
                             stock_vs_reference={m:int((bits(cell[1]) != bits(reference)).sum())
                                                 for m,cell in panels.items()},
                             raw_q_changed_words=int((bits(a[1][:,:512]) != bits(b[1][:,:512])).sum()),
                             raw_k_changed_words=int((bits(a[1][:,512:]) != bits(b[1][:,512:])).sum()),
                             full_reference_sha256=digest(reference),
                             affected_reference_sha256=digest(reference[offsets]),
                             certified_words=sum(tile["fp64_interval_certified"] for tile in proof),
                             rational_checks=sum(tile["exact_rational_checks"] for tile in proof))
    with os.fdopen(os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
        torch.save(saved, stream)
    return dict(layer=3, rank_summaries=summary, manifest=manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(certify(args.captures, args.checkpoint, args.output), indent=2))
