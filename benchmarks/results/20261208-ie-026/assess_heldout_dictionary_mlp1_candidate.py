"""Verify shared gate-up substitution, routed controls and verifier output."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from assess_heldout_dictionary_attn_hc1_candidate import assess as assess_attention
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_heldout_qsa7 import capture
from assess_successor_stock_holdout import read
from replay_qsa3_qkv import digest

STAGES = ("router_input", "router_logits", "experts_input", "down.input", "down.output",
          "gate.input", "gate.output", "shared_output", "routed_before_combine", "experts_output")


def assess(root, stock, gdn, hc, ple, frontier, attention, mlp, predecessor):
    report = assess_attention(root, stock, gdn, hc, ple, frontier, attention)
    previous = read(predecessor)
    for rank, cases in report["attn_hc1"].items():
        for actual, expected in zip(cases, previous["attn_hc1"][str(rank)], strict=True):
            if any(value != expected[key] for key, value in actual.items() if key != "step"):
                raise ValueError("shared gate-up intervention changed its certified attention predecessor")
    observer = root / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    baseline = read(mlp)["ranks"]
    report["mlp1"] = {}
    for rank in (0, 1):
        reference = baseline[str(rank)]["projections"]["gate-up"]
        raw = (observer / f"mlp1-rank-{rank}.raw").read_bytes()
        exact_sha = reference["cases"][0]["exact_sha256"]
        if len(raw) != 4 * 1024 or hashlib.sha256(raw).hexdigest() != exact_sha:
            raise ValueError("shared projection reference rows failed authentication")
        mask = [i for i, count in enumerate(reference["cases"][1]["stock_vs_solo"]) if count]
        cases = []
        for layout, prior in zip(placements, reference["cases"], strict=True):
            step, slot, rows = layout
            _, frame = capture(observer, rank, *layout, reference["weight_sha256"], family="mlp1", kind="gate-up")
            if digest(frame["input"]) != prior["input_sha256"] or digest(frame["stock"]) != prior["stock_sha256"]:
                raise ValueError("shared gate-up changed the stock operands or output")
            stock_bytes = frame["stock"].view(torch.uint8).numpy().tobytes()
            segments = [raw[i:i + 1024] if i // 1024 in mask else stock_bytes[i:i + 1024]
                        for i in range(0, len(raw), 1024)]
            expected = dict(rank=rank, step=step, slot=slot, rows=rows,
                            row_mask=mask, exact_sha256=exact_sha, peers_exact=True,
                            effective_sha256=hashlib.sha256(b"".join(segments)).hexdigest())
            observed = read(observer / f"dictionary-mlp1-causal-rank-{rank}-step-{step:03}.json")
            if observed != expected:
                raise ValueError("shared gate-up replay differs from the independently masked reference")
            if fingerprint(observer, rank, step, slot, "mlp1.gate-up.effective") != [
                hashlib.sha256(segment).hexdigest() for segment in segments
            ]:
                raise ValueError("shared gate-up live result differs from the sealed row mask")
            frame_fingerprints = {site: fingerprint(observer, rank, step, slot, f"mlp1.{site}") for site in STAGES}
            cases.append(dict(step=step, slot=slot, rows=rows, application=observed, fingerprints=frame_fingerprints))
        solo = cases[0]["fingerprints"]
        for case in cases:
            case["changed_positions"] = {
                site: [46 + i for i, (a, b) in enumerate(zip(solo[site], values, strict=True)) if a != b]
                for site, values in case["fingerprints"].items() if solo[site] != values
            }
        report["mlp1"][rank] = cases
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "gdn", "hc", "ple", "frontier", "attention", "mlp", "predecessor"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.stock, args.gdn, args.hc, args.ple,
                            args.frontier, args.attention, args.mlp, args.predecessor), indent=2))
