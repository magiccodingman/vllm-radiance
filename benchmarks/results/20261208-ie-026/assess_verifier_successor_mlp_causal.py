"""Grade composition of the two independent position-53 HC corrections."""

import argparse
import json
from pathlib import Path

from assess_verifier_successor_hc_causal import compare, read


def capture(root, rank, step):
    observer = root / "panel-3/observer"
    packet = read(observer, f"packet-rank-{rank}-step-{step:03}.json")
    frame = read(observer, f"target-layer-rank-{rank}-step-{step:03}.json")
    verifier = read(observer, f"target-verifier-rank-{rank}-step-{step:03}.json")
    slot = packet["successor_slot"]
    first, end = packet["query_starts"][slot:slot + 2]
    if (packet["positions"][first:end] != [53, 54, 55, 56]
            or frame["owner"] != packet["owners"][slot] or verifier["owner"] != frame["owner"]):
        raise ValueError("lost authenticated successor lineage")
    return frame["sites"], verifier, tuple(packet[name][slot] for name in (
        "input_hmac", "proposal_hmac", "seed_hmac",
    ))


def assess(solo, attention_only, both, reference):
    rank_records = {}
    for rank in range(2):
        left, baseline, candidate = (
            capture(solo, rank, 5),
            capture(attention_only, rank, 8),
            capture(both, rank, 8),
        )
        if left[2] != baseline[2] or baseline[2] != candidate[2]:
            raise ValueError("focal scheduled input changed")
        initial, final = compare(left[0], baseline[0]), compare(left[0], candidate[0])
        observer = both / "panel-3/observer"
        receipt = read(observer, f"successor-hc-mlp-intervention-rank-{rank}.json")
        if receipt != {
            "rank": rank, "step": 8, "position": 53, "other_words_exact": True,
            "reference_sha256": reference["reference_low_rank_at_position_53_sha256"],
        }:
            raise ValueError("the MLP intervention receipt failed authentication")
        if read(observer, f"successor-hc-intervention-rank-{rank}.json") != read(
            attention_only / "panel-3/observer", f"successor-hc-intervention-rank-{rank}.json",
        ):
            raise ValueError("the attention intervention changed")
        if (initial["successor.layer0.mlp.down"] != [53] or final["successor.layer0.mlp.down"]
                or final["successor.layer0.attention_result"]):
            raise ValueError("the composed intervention did not restore its immediate projection gates")
        rank_records[rank] = {
            "attention_only_differences_from_solo": initial,
            "both_corrections_differences_from_solo": final,
            "raw_target_logits_match_solo": left[1]["hashes"]["target_logits"] == candidate[1]["hashes"]["target_logits"],
            "accepted_ids_match_solo": left[1]["emitted_token_sha256"] == candidate[1]["emitted_token_sha256"],
            "mlp_intervention": receipt,
        }
    for wave in ("off-before", "off-after"):
        for suffix in (".json", "-positions.json"):
            path = f"panel-3/{wave}{suffix}"
            if (attention_only / path).read_bytes() != (both / path).read_bytes():
                raise ValueError("frozen observer-off wire changed")
    restored = read(both, "restored-stream.json")
    if not restored["done"] or not restored["content_chunks"] or not restored["finish_events"]:
        raise ValueError("missing restored stream smoke")
    return {"ranks": rank_records, "restored_stream": restored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solo", "attention_only", "both", "reference"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    print(json.dumps(assess(a.solo, a.attention_only, a.both,
                            json.loads(a.reference.read_text())), indent=2))
