"""Seal private layer-11 operands against the matched natural cutoff fixture."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

from assess_qsa_cutoff_key_only import assess, rows
from qwen_r9700_lab.diagnostic_contract import require_sha
from seal_qsa_projection_panel import checkpoint_weight


def without_owner(records):
    return [{key: value for key, value in row.items() if key != "owner"} for row in records]


def seal(run, control, stock):
    captures = run / "target/captures"
    compared = assess(stock, run, full_span=True, natural=True)
    if compared != assess(stock, control, full_span=True, natural=True):
        raise ValueError("private capture changed the matched cutoff")
    wire = rows(run, "held-width3.json")
    prior = rows(control, "held-width3.json")
    for wave, original in zip(wire, prior, strict=True):
        if wave["label"] != original["label"] or without_owner(wave["outputs"]) != without_owner(original["outputs"]):
            raise ValueError("private capture changed a frozen natural output")

    target = run / "target"
    frozen = json.loads((target / "qsa-selector-span-manifest.json").read_text())
    weight = checkpoint_weight(Path((target / "model-path.txt").read_text().strip()), 11)
    ranks, files = {}, []
    for rank in (0, 1):
        for name in ("qsa-cutoff-margin", "qsa-selector-span-causal"):
            relative = f"captures/{name}-rank{rank}.jsonl"
            if without_owner(rows(run, relative)) != without_owner(rows(control, relative)):
                raise ValueError("private capture changed frozen fingerprints")
        shapes = ranks[str(rank)] = {}
        causal = rows(run, f"captures/qsa-selector-span-causal-rank{rank}.jsonl")
        for label, operation in zip(("baseline", "swap", "later-peer"), causal, strict=True):
            size = compared[str(rank)][label]["selector_rows"]
            source = frozen[str(rank)][str(size)]
            receipt = dict(first_row=source["first_row"], rows={
                name: sha256("".join(map(require_sha, fingerprints)).encode("ascii")).hexdigest()
                for name, fingerprints in source["operands"].items()
            }, focal_k_reference=require_sha(operation["reference_key_sha256"]))
            if shapes.setdefault(str(size), receipt) != receipt:
                raise ValueError("reference changed within packed geometry")
        if set(shapes) != {"2846", "2853"}:
            raise ValueError("bounded packed panel is incomplete")
        for size in shapes:
            path = captures / f"qsa-private-panel-rank{rank}-m{size}.pt"
            stat = path.stat()
            if stat.st_mode & 0o077 or not 0 < stat.st_size <= 16 * 1024**2:
                raise ValueError("private projection file exceeds its bounds")
            with path.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
            files.append(dict(rank=rank, packed=int(size), size=stat.st_size, file_sha256=digest))
    return dict(layer=11, first=10880, span=1424, weight=weight, ranks=ranks,
                observer_exact=True, private_fixtures=files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "control", "stock"):
        parser.add_argument(name, type=Path)
    print(json.dumps(seal(**vars(parser.parse_args())), indent=2))
