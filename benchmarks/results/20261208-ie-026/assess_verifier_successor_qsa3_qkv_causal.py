"""Authenticate the two-arm QKV intervention and locate its next numerical boundary."""

import argparse
import json
from pathlib import Path

from assess_verifier_successor_hc_causal import compare, read
from assess_verifier_successor_mlp_causal import capture


def assess(solo, mixed, frozen_solo, frozen_mixed, reference):
    layer = reference["layer"]
    if layer not in (3, 7):
        raise ValueError("unsupported sealed QKV intervention layer")
    family = f"qsa{layer}"
    prefix = "qsa" if layer == 3 else family
    tracked = (f"{prefix}.", f"layer{layer}.", f"successor.layer{layer}.", "exit.")
    ranks = {}
    for rank in (0, 1):
        accepted, initial = [], []
        cell, = [c for c in reference["cells"] if c["kind"] == "qkv" and c["rank"] == rank]
        rows = [r for r in cell["matched_input_evidence"] if r["stock_solo_vs_mixed"]]
        for name, trial, control, step in (
            ("solo", solo, frozen_solo, 5), ("mixed", mixed, frozen_mixed, 8),
        ):
            observed, frozen = capture(trial, rank, step), capture(control, rank, step)
            receipt = read(trial / "panel-3/observer", f"successor-{family}-qkv-intervention-rank-{rank}.json")
            if receipt != {
                "rank": rank, "step": step, "placement": name,
                "positions": [r["position"] for r in rows],
                "canonical_sha256": [r["canonical_sha256"] for r in rows],
                "other_rows_exact": True,
            }:
                raise ValueError("QKV reference receipt differs from the independent plan")
            if observed[2] != frozen[2]:
                raise ValueError("focal scheduled input changed")
            packet_file = f"panel-3/observer/packet-rank-{rank}-step-{step:03}.json"
            packet, stock_packet = read(trial, packet_file), read(control, packet_file)
            geometry = (
                "computed_tokens_host", "graph_mode", "logit_offsets", "padded_rows",
                "input_hmac", "proposal_hmac", "seed_hmac", "positions", "proposed_drafts",
                "query_starts", "real_rows", "successor_slot",
            )
            if any(packet[key] != stock_packet[key] for key in geometry):
                raise ValueError("frozen focal or peer geometry changed")
            for site in (f"{prefix}.input", f"{prefix}.raw-qkv",
                         *(f"exit.{index:02d}.block" for index in range(layer))):
                if observed[0][site] != frozen[0][site]:
                    raise ValueError(f"intervention changed upstream site {site}")
            expected = list(frozen[0][f"{prefix}.effective-qkv"])
            for row in rows:
                expected[row["position"] - 53] = row["canonical_sha256"]
            if observed[0][f"{prefix}.effective-qkv"] != expected:
                raise ValueError("effective QKV differs from the sealed reference or an untouched row")
            accepted.append(observed)
            initial.append(frozen)
        before = compare(initial[0][0], initial[1][0])
        after = compare(accepted[0][0], accepted[1][0])
        if not before[f"{prefix}.raw-qkv"] or after[f"{prefix}.effective-qkv"]:
            raise ValueError("QKV intervention did not restore the effective projection")
        ranks[rank] = {
            "baseline": {site: rows for site, rows in before.items() if site.startswith(tracked)},
            "canonical_qkv": {site: rows for site, rows in after.items() if site.startswith(tracked)},
            "emitted_tokens_equal": accepted[0][1]["emitted_token_sha256"] == accepted[1][1]["emitted_token_sha256"],
            "raw_target_logits_equal": (
                accepted[0][1]["hashes"]["target_logits"] == accepted[1][1]["hashes"]["target_logits"]
            ),
        }
    for trial, frozen in ((solo, frozen_solo), (mixed, frozen_mixed)):
        for wave in ("off-before", "off-after"):
            for suffix in (".json", "-positions.json"):
                rel = f"panel-3/{wave}{suffix}"
                if (trial / rel).read_bytes() != (frozen / rel).read_bytes():
                    raise ValueError("observer-off control changed")
    restored = {name: read(root, "restored-stream.json") for name, root in (("solo", solo), ("mixed", mixed))}
    if not all(item["done"] and item["content_chunks"] and item["finish_events"] for item in restored.values()):
        raise ValueError("missing experimental stream restoration")
    return {"ranks": ranks, "restored_streams": restored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("solo", "mixed", "frozen_solo", "frozen_mixed", "reference"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.frozen_solo, args.frozen_mixed,
                            json.loads(args.reference.read_text())), indent=2))
