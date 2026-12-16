"""Verify the sealed vocabulary substitution against both frozen placements."""

import argparse
import json
from pathlib import Path

from assess_successor_gdn_staged_holdout import verify_controls
from assess_verifier_successor_hc_causal import compare, read


def assess(solo, mixed, original_solo, original_mixed, frozen_solo, frozen_mixed, *, live=False):
    arms = (("solo", solo, original_solo, frozen_solo, 5), ("mixed", mixed, original_mixed, frozen_mixed, 8))
    reference = read(original_mixed / "reference", "vocabulary-independent.json")
    restore = {name: read(root, "restored-stream.json") for name, root, *_ in arms}
    if not all(r["done"] and r["content_chunks"] and r["finish_events"] for r in restore.values()):
        raise ValueError("missing restore checks")
    ranks = {}
    for rank in (0, 1):
        records = {}
        for name, root, original, frozen, step in arms:
            after = verify_controls(root, frozen, rank, step, tail=True)
            before = verify_controls(original, frozen, rank, step, tail=True)
            if after[0] != before[0] or after[2] != before[2]:
                raise ValueError("vocabulary substitution changed upstream execution")
            p, q = (path / "panel-3/observer" for path in (root, original))
            for site in ("final.sample", "lm-head.hidden", "lm-head.local"):
                filename = f"successor-tail-{site}-rank-{rank}.json"
                if (p / filename).read_bytes() != (q / filename).read_bytes():
                    raise ValueError(f"the frozen pre-substitution {site} changed")
            for old in q.glob(f"successor-*-intervention-rank-{rank}.json"):
                if old.read_bytes() != (p / old.name).read_bytes():
                    raise ValueError("an earlier intervention changed")
            receipt = read(p, f"successor-vocabulary-intervention-rank-{rank}.json")
            metrics = receipt.pop("live_projection", None)
            if live:
                if (not metrics or metrics.get("max_tile_columns") != 6144
                        or not 0 < metrics.get("max_declared_tile_workspace_bytes", 0) <= 64 * 1024**2
                        or not metrics.get("project_and_copy_gpu_ms", 0) > 0
                        or not metrics.get("project_and_copy_wall_ms", 0) > 0):
                    raise ValueError("the staged vocabulary route did not report its bounded live execution")
            elif metrics is not None:
                raise ValueError("unexpected live vocabulary execution in sealed-row diagnostic")
            if receipt != {"rank": rank, "step": step, "placement": name,
                           "reference_sha256": reference["ranks"][str(rank)]["reference_sha256"],
                           "peer_logits_exact": True}:
                raise ValueError("vocabulary reference or peer logits failed authentication")
            if live:
                receipt["live_projection"] = metrics
            records[name] = (before, after, receipt)
        a, b = (records[name][1] for name in ("solo", "mixed"))
        ranks[rank] = {
            "decoder_exit_differences": {k: v for k, v in compare(a[0], b[0]).items()
                                         if k.startswith("exit.") and v},
            "raw_target_logits_before_equal": (
                records["solo"][0][1]["hashes"]["target_logits"] ==
                records["mixed"][0][1]["hashes"]["target_logits"]
            ),
            "raw_target_logits_after_equal": a[1]["hashes"]["target_logits"] == b[1]["hashes"]["target_logits"],
            "canonical_raw_target_logits_sha256": {name: record[1][1]["hashes"]["target_logits"]
                                                    for name, record in records.items()},
            "emitted_tokens_equal": a[1]["emitted_token_sha256"] == b[1]["emitted_token_sha256"],
            "receipts": {name: record[2] for name, record in records.items()},
        }
    return {"ranks": ranks, "restored_streams": restore}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("solo", "mixed", "original_solo", "original_mixed", "frozen_solo", "frozen_mixed")
    for name in names:
        parser.add_argument(name, type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assess(*(getattr(args, name) for name in names), live=args.live), indent=2))
