"""Grade the live QSA7 certificate and downstream held-out placement behavior."""

import argparse
import hashlib
import json
from pathlib import Path

from assess_heldout_qsa7 import boundaries
from assess_successor_stock_holdout import opening, read


def assess(root, stock):
    stream = read(root / "restored-stream.json")
    if not (stream["done"] and stream["content_chunks"] and stream["finish_events"]):
        raise ValueError("missing restored endpoint stream")
    for wave in ("off-before", "off-after"):
        path = f"panel-1/{wave}-positions.json"
        if (root / path).read_bytes() != (stock / path).read_bytes():
            raise ValueError("candidate changed the stock observer-off wire")
    observer = root / "panel-1/observer"
    manifest = (observer / "heldout-qsa7-reference.seal").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != (observer / "target-heldout-qsa7-apply").read_text().strip():
        raise ValueError("candidate manifest seal differs")
    certificate = json.loads(manifest)
    report = {}
    rank_layouts = {}
    for rank in (0, 1):
        cases = []
        for path in sorted(observer.glob(f"heldout-qsa7-apply-rank-{rank}-step-*.json")):
            case = read(path)
            step, slot, rows = (case[key] for key in ("step", "slot", "rows"))
            packet = read(observer / f"packet-rank-{rank}-step-{step:03}.json")
            identities = opening(packet, slot)
            if (case["rank"] != rank or not case["peers_exact"] or packet["rank"] != rank
                    or packet["real_rows"] != rows
                    or identities["positions"] != [45, 46, 47, 48]
                    or identities["input_hmac"] != certificate["input_hmac"]
                    or case["output_sha256"] != certificate[str(rank)]["exact"]):
                raise ValueError("live arithmetic receipt lost row, peer, or certificate identity")
            verifier = read(observer / f"target-verifier-rank-{rank}-step-{step:03}.json")
            if (verifier["rank"], verifier["step"], verifier["slot"], verifier["owner"]) != (
                rank, step, slot, packet["owners"][slot]
            ):
                raise ValueError("candidate logits have a mismatched owner or layout")
            sites = boundaries(observer, rank, step, slot)
            exits = []
            for layer in range(40):
                site = f"exit.{layer:02d}.block"
                item = read(observer / f"heldout-{site}-rank-{rank}-step-{step:03}.json")
                if (item["rank"], item["step"], item["slot"], item["site"], len(item["sha256"])) != (
                    rank, step, slot, site, 4
                ):
                    raise ValueError(f"invalid held-out candidate exit {site}")
                exits.append(item["sha256"])
            cases.append((case, identities, verifier, sites, exits))
        layouts = [(case["rows"], case["slot"]) for case, *_ in cases]
        if layouts[0:1] != [(4, 0)] or layouts[-1:] != [(4, 0)] or sorted(layouts[1:-1]) != [(8, 0), (8, 1)]:
            raise ValueError("missing either solo repeat or mixed placement")
        rank_layouts[rank] = [(case["step"], case["rows"], case["slot"]) for case, *_ in cases]
        _, identity, control, control_sites, control_exits = cases[0]
        comparisons = []
        for case, actual, verifier, sites, exits in cases[1:]:
            if actual != identity or sites.keys() != control_sites.keys():
                raise ValueError("candidate history or measured boundary set changed")
            changed_exits = {
                layer: [45 + row for row, (a, b) in enumerate(zip(lhs, rhs, strict=True)) if a != b]
                for layer, (lhs, rhs) in enumerate(zip(control_exits, exits, strict=True)) if lhs != rhs
            }
            comparisons.append(dict(
                step=case["step"], rows=case["rows"], slot=case["slot"],
                effective_qkv_exact=sites["qsa7.effective-qkv"] == control_sites["qsa7.effective-qkv"],
                changed_block7_boundaries=[site for site in sorted(sites)
                                          if sites[site] != control_sites[site]],
                first_different_exit=next(iter(changed_exits.items()), None),
                different_exit_count=len(changed_exits),
                raw_target_logits_exact=verifier["hashes"]["target_logits"] == control["hashes"]["target_logits"],
                sampled_tensor_exact=verifier["hashes"]["sampled_ids"] == control["hashes"]["sampled_ids"],
                accepted_wire_exact=all(verifier[k] == control[k] for k in (
                    "accepted_wire_hmac", "sampled_count", "rejected_count"
                )),
            ))
        report[rank] = dict(receipts=[case for case, *_ in cases], comparisons=comparisons)
    if rank_layouts[0] != rank_layouts[1]:
        raise ValueError("ranks disagree about candidate placements")
    return dict(ranks=report, observer_off_positions_exact=True, restored_stream=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stock", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.root, args.stock), indent=2))
