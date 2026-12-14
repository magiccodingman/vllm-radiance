"""Grade the strictly rejected layer-30 stock replay as causal evidence."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


PIN = "43bdfb0315e259f5d0f8855c5cde4684f752a8544b8f14d91f0d739421ea9b6d"
SITES = ("layer30.attention_input", "gdn30.qkv", "layer30.attention_result",
         "layer30.mlp_input", "exit.30.residual", "exit.30.block", "exit.30.injection")


def read(path):
    return json.loads(path.read_text())


def frames(root, frontier=False):
    values = {}
    for path in sorted((root / "observer").glob("target-layer-rank-*.json")):
        frame = read(path)
        rank, step, slot = (frame[k] for k in ("rank", "step", "slot"))
        suffix = f"rank-{rank}-step-{step:03}.json"
        packet = read(root / "observer" / f"packet-{suffix}")
        verifier = read(root / "observer" / f"target-verifier-{suffix}")
        start, stop = packet["query_starts"][slot:slot + 2]
        signature = (rank, slot, len(packet["owners"]), packet["input_hmac"][slot],
                     tuple(packet["positions"][start:stop]), tuple(packet["query_starts"]))
        if (frame["owner"] != packet["owners"][slot] or frame["owner"] != verifier["owner"]
                or verifier["slot"] != slot or stop-start != 4 or packet["graph_mode"] != "NONE"
                or packet["positions"][start:stop] != [49, 50, 51, 52]
                or any(len(frame["sites"][site]) != 4 for site in SITES
                       + (("gdn30.a", "gdn30.b", "gdn30.conv") if frontier else ()))):
            raise ValueError(f"invalid focal frame {path.name}")
        values.setdefault(signature, []).append((frame, verifier))
    if sum(map(len, values.values())) != 8:
        raise ValueError("expected four matched frames per rank")
    return values


def grade(baseline, trial):
    wire = {wave: sha256((trial / f"{wave}.json").read_bytes()).hexdigest()
            for wave in ("off-before", "on", "off-after")}
    if (wire["on"] != PIN or (trial / "rejected-on-retained.sha256").read_text().strip() != PIN
            or any((trial / f"{wave}.json").read_bytes() != (baseline / f"{wave}.json").read_bytes()
                   for wave in ("off-before", "off-after"))
            or (trial / "observer-key").read_bytes() != (baseline / "observer-key").read_bytes()):
        raise ValueError("rejected-wire or frozen control identity failed")
    frontier = (trial / "observer" / "target-gdn30-conv-frontier").is_file()
    previous, live = frames(baseline), frames(trial, frontier)
    if previous.keys() != live.keys():
        raise ValueError("focal packet identity changed")
    family = {}
    for path in (trial / "observer").glob("family-rank-*.json"):
        row = read(path)
        if row["site"] == "30.linear_attn.qkvz":
            key = row["rank"], row["step"]
            if key in family:
                raise ValueError("duplicate layer-30 substitution receipt")
            family[key] = row
    results = []
    solo = {}
    for signature, prior_rows in previous.items():
        rank, slot, count, *_ = signature
        for (prior, old_v), (actual, new_v) in zip(prior_rows, live[signature], strict=True):
            upstream = {site for site in prior["sites"]
                        if site not in SITES or site == "layer30.attention_input"}
            if any(prior["sites"][site] != actual["sites"].get(site) for site in upstream):
                raise ValueError("common upstream stage changed")
            if count == 1:
                if any(prior["sites"][site] != actual["sites"].get(site) for site in prior["sites"]):
                    raise ValueError("stock solo layer receipts changed")
                if (old_v["hashes"]["target_logits"] != new_v["hashes"]["target_logits"]
                        or old_v["accepted_wire_hmac"] != new_v["accepted_wire_hmac"]):
                    raise ValueError("stock solo verifier changed")
                solo.setdefault(rank, []).append((actual, new_v))
                continue
            row = family.pop((rank, actual["step"]))
            if (row["slot"] != slot or row["owner"] != actual["owner"]
                    or not all(row["input_exact"]) or not all(row["replay_exact"])
                    or not all(row["peer_exact"])):
                raise ValueError("layer-30 substitution did not preserve its focal and peer contracts")
            results.append((rank, prior, actual, old_v, new_v, row))
    if family or len(results) != 4 or any(len(solo[rank]) != 2 for rank in (0, 1)):
        raise ValueError("incomplete paired substitution or solo evidence")
    return {"wire_sha256": wire, "strict_wire_accepted": False, "paired": [
        {"rank": rank, "step": actual["step"], "slot": actual["slot"],
         "stock_projection_differing_rows": [i for i, equal in enumerate(row["stock_exact"]) if not equal],
         "changed_boundaries": [site for site in SITES if prior["sites"][site] != actual["sites"][site]],
         "differing_from_solo": [
             {"solo_step": control["step"],
              "layer30": [site for site in SITES + (("gdn30.a", "gdn30.b", "gdn30.conv") if frontier else ())
                          if actual["sites"][site] != control["sites"][site]],
              "raw_target_logits_exact": new_v["hashes"]["target_logits"] == sv["hashes"]["target_logits"],
              "accepted_ids_exact": new_v["accepted_wire_hmac"] == sv["accepted_wire_hmac"]}
             for control, sv in solo[rank]
         ],
         "raw_target_logits_changed": old_v["hashes"]["target_logits"] != new_v["hashes"]["target_logits"],
         "accepted_ids_changed": old_v["accepted_wire_hmac"] != new_v["accepted_wire_hmac"]}
        for rank, prior, actual, old_v, new_v, row in results
    ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    print(json.dumps(grade(args.baseline, args.trial), indent=2))


if __name__ == "__main__":
    main()
