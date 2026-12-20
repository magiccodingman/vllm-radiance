"""Compare the certified successor HC substitution with frozen solo and mixed captures."""

import argparse
import json
from pathlib import Path


def read(root, name):
    return json.loads((root / name).read_text())


def compare(left, right):
    if left.keys() != right.keys():
        raise ValueError("trace site coverage changed")
    return {name: [53 + i for i, (a, b) in enumerate(zip(left[name], right[name], strict=True))
                   if a != b] for name in sorted(left)}


def assess(solo, stock, candidate, reference):
    ranks = {}
    for rank in (0, 1):
        captures = []
        for root, step in ((solo, 5), (stock, 8), (candidate, 8)):
            observer = root / "panel-3/observer"
            packet = read(observer, f"packet-rank-{rank}-step-{step:03}.json")
            trace = read(observer, f"target-layer-rank-{rank}-step-{step:03}.json")
            verifier = read(observer, f"target-verifier-rank-{rank}-step-{step:03}.json")
            slot = packet["successor_slot"]
            first, end = packet["query_starts"][slot:slot + 2]
            if (packet["positions"][first:end] != [53, 54, 55, 56]
                    or trace["owner"] != packet["owners"][slot]
                    or verifier["owner"] != packet["owners"][slot]):
                raise ValueError("candidate departed from the authenticated successor lineage")
            captures.append((trace["sites"], verifier,
                             tuple(packet[name][slot] for name in ("input_hmac", "proposal_hmac", "seed_hmac"))))
        left, before, after = captures
        if left[2] != before[2] or before[2] != after[2]:
            raise ValueError("focal input or proposal changed during the intervention")
        intervention = read(candidate / "panel-3/observer", f"successor-hc-intervention-rank-{rank}.json")
        if intervention != {
            "rank": rank, "step": 8, "position": 53, "other_words_exact": True,
            "reference_sha256": reference["reference_low_rank_at_position_53_sha256"],
        }:
            raise ValueError("missing exact intervention receipt")
        initial = compare(left[0], before[0])
        final = compare(left[0], after[0])
        if (initial["successor.layer0.hc_down"] != [53] or final["successor.layer0.hc_down"]
                or any(final[f"successor.layer0.{site}"] for site in ("layer_input", "mix_input", "hc_norm"))):
            raise ValueError("the sealed projection did not restore its immediate result")
        ranks[rank] = {
            "stock_mixed_differences_from_solo": initial,
            "corrected_mixed_differences_from_solo": final,
            "raw_target_logits_match_solo": left[1]["hashes"]["target_logits"] == after[1]["hashes"]["target_logits"],
            "accepted_token_ids_match_solo": left[1]["emitted_token_sha256"] == after[1]["emitted_token_sha256"],
            "intervention": intervention,
        }
    for wave in ("off-before", "off-after"):
        for suffix in (".json", "-positions.json"):
            path = f"panel-3/{wave}{suffix}"
            if (stock / path).read_bytes() != (candidate / path).read_bytes():
                raise ValueError(f"frozen {wave} evidence changed")
    restored = read(candidate, "restored-stream.json")
    if not restored["done"] or not restored["content_chunks"] or not restored["finish_events"]:
        raise ValueError("missing restored experimental stream smoke")
    return {"ranks": ranks, "restored_stream": restored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("solo", "stock", "candidate", "reference"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.solo, args.stock, args.candidate,
                            json.loads(args.reference.read_text())), indent=2))
