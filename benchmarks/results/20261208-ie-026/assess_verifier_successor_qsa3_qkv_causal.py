"""Authenticate sealed packed and output projection interventions against frozen replay."""

import argparse
import json
from pathlib import Path

from assess_verifier_successor_hc_causal import compare, read
from assess_verifier_successor_layer2 import state
from assess_verifier_successor_mlp_causal import capture


def assess(solo, mixed, frozen_solo, frozen_mixed, reference, *, output_projection=False, adjacent_prefixes=()):
    layer = reference["layer"]
    if layer not in (3, 7, 9, 10, 12, 13, 14, 15, 16):
        raise ValueError("unsupported sealed packed projection intervention layer")
    is_gdn = layer in (9, 10, 12, 13, 14, 16)
    if is_gdn:
        family = prefix = f"gdn{layer}"
        site_prefix = prefix if layer == 9 else f"successor.layer{layer}"
        kind, input_site, raw_site, effective_site = (
            "qkvz", f"{site_prefix}.qkvz_input", f"{site_prefix}.qkvz_raw", f"{site_prefix}.qkvz_effective",
        )
    else:
        family = f"qsa{layer}"
        prefix = "qsa" if layer == 3 else family
        kind, input_site, raw_site, effective_site = (
            "qkv", f"{prefix}.input", f"{prefix}.raw-qkv", f"{prefix}.effective-qkv",
        )
    if output_projection:
        if layer not in (12, 14, 16):
            raise ValueError("unsupported sealed GDN output intervention layer")
        kind, input_site, raw_site, effective_site = (
            "out", f"{prefix}.normalized", f"{prefix}.out_local", f"{site_prefix}.out_effective",
        )
    tracked = (f"{prefix}.", f"layer{layer}.", f"successor.layer{layer}.", "exit.", *adjacent_prefixes)
    ranks = {}
    for rank in (0, 1):
        accepted, initial = [], []
        cell, = [c for c in reference["cells"] if c["kind"] == kind and c["rank"] == rank]
        rows = [r for r in cell["matched_input_evidence"] if r["stock_solo_vs_mixed"]]
        for name, trial, control, step in (
            ("solo", solo, frozen_solo, 5), ("mixed", mixed, frozen_mixed, 8),
        ):
            observed, frozen = capture(trial, rank, step), capture(control, rank, step)
            receipt = read(trial / "panel-3/observer", f"successor-{family}-{kind}-intervention-rank-{rank}.json")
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
            for site in (input_site, raw_site,
                         *(f"exit.{index:02d}.block" for index in range(layer))):
                if observed[0][site] != frozen[0][site]:
                    raise ValueError(f"intervention changed upstream site {site}")
            if output_projection and observed[0][f"{site_prefix}.qkvz_effective"] != frozen[0][
                f"{site_prefix}.qkvz_effective"
            ]:
                raise ValueError("output intervention changed the prior QKVZ correction")
            if is_gdn and layer != 16:
                new_state = state(trial, rank, step, layer=layer)
                old_state = state(control, rank, step, layer=layer)
                if any(new_state[key] != old_state[key] for key in (
                    "accepted_tokens", "history_window", "convolution_sha256", "recurrent_sha256",
                )):
                    raise ValueError("projection intervention changed incoming GDN state")
            expected = list(frozen[0].get(effective_site, frozen[0][raw_site]))
            for row in rows:
                expected[row["position"] - 53] = row["canonical_sha256"]
            if observed[0][effective_site] != expected:
                raise ValueError("effective projection differs from the sealed reference or an untouched row")
            if any(not any(site.startswith(prefix) for site in observed[0]) for prefix in adjacent_prefixes):
                raise ValueError("missing requested adjacent observer scope")
            accepted.append(observed)
            initial.append(frozen)
        before = compare(initial[0][0], initial[1][0])
        after = compare(accepted[0][0], accepted[1][0])
        if not before[raw_site] or after[effective_site]:
            raise ValueError("intervention did not restore the effective projection")
        ranks[rank] = {
            "baseline": {site: rows for site, rows in before.items() if site.startswith(tracked)},
            ("canonical_out" if output_projection else "canonical_qkv"): {
                site: rows for site, rows in after.items() if site.startswith(tracked)
            },
            "emitted_tokens_equal": accepted[0][1]["emitted_token_sha256"] == accepted[1][1]["emitted_token_sha256"],
            "first_differing_decoder_exit": next(
                (int(site.split(".")[1]) for site, positions in after.items()
                 if site.startswith("exit.") and site.endswith(".block") and positions), None,
            ),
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
    report = {"ranks": ranks, "restored_streams": restored}
    if layer == 16:
        report["incoming_gdn_state_comparison"] = "uncaptured in the scoped projection replay"
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("solo", "mixed", "frozen_solo", "frozen_mixed", "reference"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--output-projection", action="store_true")
    parser.add_argument("--also-prefix", action="append", default=[])
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.mixed, args.frozen_solo, args.frozen_mixed,
                            json.loads(args.reference.read_text()),
                            output_projection=args.output_projection, adjacent_prefixes=args.also_prefix), indent=2))
