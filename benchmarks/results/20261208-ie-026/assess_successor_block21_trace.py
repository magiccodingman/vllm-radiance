"""Grade decoder boundary taps without changing the staged projection replay."""

import argparse
import json
from pathlib import Path

from assess_successor_gdn_staged_holdout import verify_controls
from assess_verifier_successor_hc_causal import compare, read


PREFIXES = {
    21: ("layer21.", "mlp21.", "gdn21."),
    27: ("layer27.", "qsa27.", "ple27."),
    31: ("layer31.", "frontier31.", "qsa31.", "ple31."),
    37: ("frontier37.", "layer37.", "gdn37.", "final.", "lm-head."),
    137: ("mlp37.", "exit.37.", "exit.38.", "exit.39."),
}
EXPECTED = {
    21: {
        "layer21.input", "layer21.attention_input", "layer21.attention_result",
        "layer21.mlp_input", "layer21.mlp_result", "layer21.hc_down", "layer21.hc_up",
        "mlp21.router_logits", "mlp21.experts_input", "mlp21.experts_output",
    },
    27: {
        "layer27.input", "layer27.post_ple", "layer27.attention_input",
        "layer27.attention_result", "layer27.mlp_input", "qsa27.main-query",
    },
    31: {
        "frontier31.carried_residual", "frontier31.attention_return", "frontier31.mlp_input",
        "frontier31.mlp_result", "layer31.attn_hc_norm", "layer31.attn_hc_down", "qsa31.selected",
    },
    37: {
        "frontier37.attention_input", "frontier37.attention_return", "frontier37.mlp_input",
        "layer37.attn_hc_norm", "layer37.attn_hc_down", "final.sample", "lm-head.hidden", "lm-head.local",
    },
    137: {
        "mlp37.router.input", "mlp37.router.output", "mlp37.experts_output",
        "mlp37.result", "exit.37.block", "exit.37.residual", "exit.37.injection",
    },
}


def verify_arm(root, frozen, original, rank, step, layer, *, expected_exit_changes=None):
    trial = verify_controls(root, frozen, rank, step, tail=True)
    baseline = verify_controls(original, frozen, rank, step, tail=True)
    changes = {site: rows for site, rows in compare(baseline[0], trial[0]).items() if rows}
    if changes != (expected_exit_changes or {}) or trial[2] != baseline[2]:
        raise ValueError("observer-on decoder or authenticated input changed")
    for field in ("target_logits", "draft_logits"):
        if trial[1]["hashes"].get(field) != baseline[1]["hashes"].get(field):
            raise ValueError(f"observer changed {field}")
    for field in ("sampled_count", "rejected_count", "accepted_wire_hmac", "emitted_token_sha256"):
        if trial[1][field] != baseline[1][field]:
            raise ValueError(f"observer changed {field}")
    p, q = (path / "panel-3/observer" for path in (root, original))
    receipts = sorted(q.glob(f"successor-gdn-staged-*-rank-{rank}.json"))
    if len(receipts) != 46:
        raise ValueError("baseline lacks complete staged projection coverage")
    for old in receipts:
        before, after = read(q, old.name), read(p, old.name)
        before.pop("prepared_gpu_ms")
        after.pop("prepared_gpu_ms")
        if before != after:
            raise ValueError(f"observer changed the staged projection receipt {old.name}")
    for old in q.glob(f"successor-*-intervention-rank-{rank}.json"):
        before, after = read(q, old.name), read(p, old.name)
        if old.name.startswith("successor-vocabulary-intervention"):
            for receipt in (before, after):
                metrics = receipt.get("live_projection")
                if metrics:
                    for key in ("project_and_copy_gpu_ms", "project_and_copy_wall_ms"):
                        metrics.pop(key)
        if before != after:
            raise ValueError(f"observer changed the sealed substitution {old.name}")
    sites = {}
    for path in p.glob(f"successor-tail-*-rank-{rank}.json"):
        receipt = read(p, path.name)
        site = receipt["site"]
        if site.startswith(PREFIXES[layer]):
            if (receipt["rank"], receipt["step"], len(receipt["sha256"])) != (rank, step, 4):
                raise ValueError(f"trace geometry changed at {site}")
            sites[site] = receipt["sha256"]
    if not EXPECTED[layer] <= sites.keys():
        raise ValueError(f"missing block-{37 if layer == 137 else layer} trace sites {sorted(EXPECTED[layer] - sites.keys())}")
    return sites


def assess(solo, mixed, frozen_solo, frozen_mixed, original_solo, original_mixed, *, layer=21, expected_solo_exit_changes=None):
    restored = {name: read(root, "restored-stream.json") for name, root in (("solo", solo), ("mixed", mixed))}
    if not all(r["done"] and r["content_chunks"] and r["finish_events"] for r in restored.values()):
        raise ValueError("experimental endpoint restoration is unverified")
    return {
        "ranks": {
            rank: compare(verify_arm(solo, frozen_solo, original_solo, rank, 5, layer,
                                     expected_exit_changes=expected_solo_exit_changes),
                          verify_arm(mixed, frozen_mixed, original_mixed, rank, 8, layer))
            for rank in (0, 1)
        },
        "restored_streams": restored,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("solo", "mixed", "frozen_solo", "frozen_mixed", "original_solo", "original_mixed")
    for name in names:
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer", type=int, choices=(21, 27, 31, 37), default=21)
    parser.add_argument("--mlp-boundaries", action="store_true")
    args = parser.parse_args()
    if args.mlp_boundaries and args.layer != 37:
        parser.error("MLP boundary trace is available for block 37")
    scope = 137 if args.mlp_boundaries else args.layer
    print(json.dumps(assess(*(getattr(args, name) for name in names), layer=scope), indent=2))
