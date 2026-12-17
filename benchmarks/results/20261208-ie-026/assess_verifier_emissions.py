"""Join frozen synthetic API token positions to guarded verifier packet emissions."""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def match_wire_emission(rows, query_positions, emitted):
    """Match every emitted token to the corresponding accepted-prefix row."""
    count = len(emitted)
    if not 0 < count <= len(query_positions):
        raise ValueError("emission count falls outside verifier query")
    expected = list(zip(query_positions[:count], emitted, strict=True))
    wire = [(row["query_position"], row["token_id"]) for row in rows]
    matches = [query_positions[:count] for offset in range(len(wire) - count + 1)
               if wire[offset:offset + count] == expected]
    if len(matches) > 1:
        raise ValueError("wire emission appears more than once at the same positions")
    return matches


def assess(panel, *, prefix_arm=None, successor=False, next_wire=False):
    if next_wire and not successor:
        raise ValueError("next wire attribution requires the corrected successor")
    if successor and prefix_arm is None:
        raise ValueError("successor attribution requires the sealed prefix arm")
    wire = read(panel / "on-positions.json")
    observer = panel / "observer"
    frames = []
    matches = {}
    expected_history = {}
    successors, next_wires = {}, {}
    for path in sorted(observer.glob("target-verifier-rank-*.json")):
        verifier = read(path)
        rank, step, slot = (verifier[name] for name in ("rank", "step", "slot"))
        packet = read(observer / f"packet-rank-{rank}-step-{step:03}.json")
        a, b = packet["query_starts"][slot:slot + 2]
        positions = packet["positions"][a:b]
        checkpoint = packet["computed_tokens_host"][slot]
        is_successor = successor and packet.get("successor_slot") == slot
        is_next = next_wire and packet.get("next_wire_slot") == slot
        width = 1 + packet["proposed_drafts"][slot] if is_successor or is_next else 4
        if (verifier["owner"] != packet["owners"][slot] or positions != verifier["query_positions"]
                or b - a != width or (not (is_successor or is_next) and checkpoint not in (49, 53))):
            raise ValueError("verifier capture lost its focal ownership or geometry")
        placement_packet, placement_slot = packet, slot
        if is_successor or is_next:
            placement_packet = read(observer / f"packet-rank-{rank}-step-{step - 1:03}.json")
            placement_slot = placement_packet["owners"].index(verifier["owner"])
            first = 56 if is_next else 53
            owner_set = next_wires if is_next else successors
            predecessor_exact = (
                placement_packet.get("successor_slot") == placement_slot if is_next
                else placement_packet["computed_tokens_host"][placement_slot] == 53
            )
            if rank in owner_set or not predecessor_exact or positions != list(range(first, first + width)):
                raise ValueError("invalid sealed successor lineage")
            if is_next:
                # The previous original prefix packet determined the wire arm.
                placement_packet = read(observer / f"packet-rank-{rank}-step-{step - 2:03}.json")
                placement_slot = placement_packet["owners"].index(verifier["owner"])
        if len(placement_packet["owners"]) == 2:
            candidates = ("paired_first" if placement_slot == 1 else "paired_reversed",)
        else:
            candidates = ("solo_before", "solo_after")
        emitted = verifier["emitted_token_sha256"]
        if len(emitted) != verifier["sampled_count"]:
            raise ValueError("verifier emission count changed")
        placements = {}
        for wave in candidates:
            rows = wire[wave]["transaction-retry"]
            placements[wave] = match_wire_emission(rows, positions, emitted)
        first_query = verifier.get("first_query_hashes")
        if is_next:
            if (not isinstance(first_query, dict) or set(first_query) != {"hidden", "target_logits"}
                    or any(not isinstance(digest, str) or len(digest) != 64 for digest in first_query.values())):
                raise ValueError("next wire frame lacks first query fingerprints")
        geometry = (rank, checkpoint, len(packet["owners"]), slot)
        if is_next:
            next_wires[rank] = placements
        elif is_successor:
            successors[rank] = placements
        else:
            matches[geometry] = matches.get(geometry, 0) + 1
        expected_history.setdefault(checkpoint, set()).add(packet["input_hmac"][slot])
        frames.append({
            "rank": rank, "step": step, "slot": slot, "owners": len(packet["owners"]),
            "computed_tokens_host": checkpoint, "query_positions": positions,
            "emission_candidates": placements, "emitted_count": len(emitted),
            "rejected_count": verifier["rejected_count"], "score_hashes": {
                name: verifier["hashes"][name] for name in ("hidden", "target_logits")
            },
            **({"first_query_hashes": first_query} if is_next else {}),
        })
    placements = {
        None: ((1, 0, 2), (2, 0, 1), (2, 1, 1)),
        "solo": ((1, 0, 1),),
        "mixed": ((1, 0, 1), (2, 1, 1)),
    }[prefix_arm]
    wanted = {(r, c, n, s): count for r in (0, 1) for c in (49, 53)
              for n, s, count in placements}
    if successor and set(successors) != {0, 1}:
        raise ValueError("missing TP rank successor captures")
    if successor:
        if successors[0] != successors[1]:
            raise ValueError("TP ranks disagree on successor wire attribution")
        anchor = "paired_first" if prefix_arm == "mixed" else "solo_before"
        candidates = successors[0].get(anchor, ())
        if len(candidates) != 1 or candidates[0][0] != 53:
            raise ValueError("successor does not uniquely own API position 53")
    if next_wire:
        if set(next_wires) != {0, 1} or next_wires[0] != next_wires[1]:
            raise ValueError("missing or unequal rank evidence for the next wire packet")
        anchor = "paired_first" if prefix_arm == "mixed" else "solo_before"
        candidates = next_wires[0].get(anchor, ())
        if len(candidates) != 1 or candidates[0][0] != 56:
            raise ValueError("next packet does not uniquely own API position 56")
    if matches != wanted:
        raise ValueError("incomplete staged verifier packet matrix")
    return {"same_scheduled_input_by_checkpoint": {
        checkpoint: len(hashes) == 1 for checkpoint, hashes in expected_history.items()
    }, "frames": frames}


def compare_successor_wire(solo, mixed, *, next_wire=False, original_solo=None, original_mixed=None):
    """Identify the first divergent wire position and its verified producer."""
    by_arm, next_packets = {}, {}
    arms = (("solo", solo, "solo_before", original_solo), ("mixed", mixed, "paired_first", original_mixed))
    for name, panel, wave, original in arms:
        captures = assess(panel, prefix_arm=name, successor=True, next_wire=next_wire)
        if next_wire:
            if original is None:
                raise ValueError("next wire comparison requires frozen arm controls")
            for label in ("off-before", "off-after", "on"):
                for suffix in (".json", "-positions.json"):
                    file = label + suffix
                    if (panel / file).read_bytes() != (original / file).read_bytes():
                        raise ValueError(f"next wire capture changed {name} {file}")
            frozen = assess(original, prefix_arm=name, successor=True)
            prefix = [frame for frame in captures["frames"] if frame["query_positions"][0] != 56]
            if prefix != frozen["frames"]:
                raise ValueError(f"next wire capture changed {name} scored packet prefix")
        if not all(captures["same_scheduled_input_by_checkpoint"].values()):
            raise ValueError("scheduled focal inputs differ within the packet bracket")
        by_rank = {0: {}, 1: {}}
        for frame in captures["frames"]:
            placements = frame["emission_candidates"].get(wave, ())
            if not placements:
                continue
            positions, = placements
            per_rank = by_rank[frame["rank"]]
            for position in positions:
                if position in per_rank:
                    raise ValueError("more than one packet claims a wire position")
                per_rank[position] = {key: frame[key] for key in ("step", "query_positions", "score_hashes")}
        if by_rank[0] != by_rank[1]:
            raise ValueError("TP ranks disagree on wire producers or raw scores")
        if next_wire:
            per_rank = []
            for rank in (0, 1):
                producer = by_rank[rank][56]
                packet = read(panel / "observer" / f"packet-rank-{rank}-step-{producer['step']:03}.json")
                slot = packet["next_wire_slot"]
                frame, = (row for row in captures["frames"] if row["rank"] == rank and row["step"] == producer["step"])
                per_rank.append(dict(
                    query_positions=frame["query_positions"], owner_count=frame["owners"],
                    sampled_count=frame["emitted_count"], rejected_count=frame["rejected_count"],
                    score_hashes=frame["score_hashes"], first_query_hashes=frame["first_query_hashes"],
                    **{field: packet[field][slot] for field in ("input_hmac", "seed_hmac", "proposal_hmac")},
                ))
            if per_rank[0] != per_rank[1]:
                raise ValueError("TP ranks disagree on the position-56 packet")
            next_packets[name] = per_rank[0]
        by_arm[name] = (read(panel / "on-positions.json")[wave]["transaction-retry"], by_rank[0])
    (a, producers_a), (b, producers_b) = by_arm.values()
    positions = [row["query_position"] for row in a]
    if (not positions or positions != [row["query_position"] for row in b]
            or positions != list(range(positions[0], positions[0] + len(positions)))):
        raise ValueError("paired wire positions do not cover the same contiguous interval")
    fields = ("token_id", "token_logprobs", "top_logprobs")
    compared = []
    for before, after in zip(a, b, strict=True):
        position = before["query_position"]
        producers = dict(solo=producers_a.get(position), mixed=producers_b.get(position))
        compared.append(dict(position=position, differences=[key for key in fields if before[key] != after[key]],
                             producers=producers))
    first_difference = next((i for i, row in enumerate(compared) if row["differences"]), len(compared))
    result = dict(solo=solo.parent.name, mixed=mixed.parent.name,
                  exact_prefix=[row["position"] for row in compared[:first_difference]],
                  first_divergent_wire=compared[first_difference] if first_difference < len(compared) else None,
                  compared=compared)
    if next_wire:
        solo_packet, mixed_packet = next_packets.values()
        result["next_packet"] = next_packets
        result["next_packet_matches"] = {
            field: solo_packet[field] == mixed_packet[field]
            for field in ("input_hmac", "seed_hmac", "proposal_hmac", "query_positions", "score_hashes", "first_query_hashes")
        }
        result["next_first_query_matches"] = {
            field: solo_packet["first_query_hashes"][field] == mixed_packet["first_query_hashes"][field]
            for field in ("hidden", "target_logits")
        }
        if not result["next_packet_matches"]["seed_hmac"]:
            raise ValueError("paired next packets do not consume the same accepted seed")
    return result


def compare_next_decoder(solo, mixed, original_solo, original_mixed, receipt, *, block2=False, gdn2=False):
    result = compare_successor_wire(solo, mixed, next_wire=True,
                                    original_solo=original_solo, original_mixed=original_mixed)
    frozen = read(receipt)
    for key in set(frozen) - {"solo", "mixed"}:
        if result.get(key) != frozen[key]:
            raise ValueError(f"decoder observation changed frozen paired result: {key}")
    first = result["first_divergent_wire"]
    if not first or first["position"] != 56:
        raise ValueError("decoder trace requires the position-56 wire witness")
    fields = ("residual", "block", "injection")
    ranks = {}
    for rank in (0, 1):
        paths = (("solo", solo), ("mixed", mixed))
        layers = {}
        for arm, panel in paths:
            frame = read(panel / "observer" / f"next-wire-decoder-rank-{rank}.json")
            if (frame["rank"] != rank or frame["step"] != first["producers"][arm]["step"]
                    or set(frame["layers"]) != {str(layer) for layer in range(40)}):
                raise ValueError(f"incomplete decoder trace for {arm}, rank {rank}")
            if any(set(row) != set(fields) for row in frame["layers"].values()):
                raise ValueError(f"incomplete block tuple for {arm}, rank {rank}")
            layers[arm] = frame["layers"]
        differences = {
            layer: [field for field in fields if layers["solo"][str(layer)][field] != layers["mixed"][str(layer)][field]]
            for layer in range(40)
        }
        ranks[rank] = dict(first_unequal_exit=next((layer for layer, fields in differences.items() if fields), None),
                           differences=differences)
        if block2:
            if ranks[rank]["first_unequal_exit"] != 2:
                raise ValueError(f"Block 2 trace changed the frozen decoder frontier on rank {rank}")
            sites = ("post_ple", "attention_residual", "attention_input", "attention_injection",
                     "attention_result", "mlp_residual", "mlp_input", "mlp_injection")
            boundaries = {}
            for arm, panel in paths:
                frame = read(panel / "observer" / f"next-wire-block2-rank-{rank}.json")
                if (frame["rank"] != rank or frame["step"] != first["producers"][arm]["step"]
                        or set(frame["boundaries"]) != set(sites)):
                    raise ValueError(f"incomplete Block 2 trace for {arm}, rank {rank}")
                boundaries[arm] = frame["boundaries"]
            ranks[rank]["block2_differences"] = [
                site for site in sites if boundaries["solo"][site] != boundaries["mixed"][site]
            ]
        if gdn2:
            if not block2 or ranks[rank]["block2_differences"][:1] != ["attention_result"]:
                raise ValueError(f"GDN2 trace changed the frozen Block 2 boundary on rank {rank}")
            expected = dict(projection={"qkvz", "ba"}, state={"conv_history", "recurrent"},
                            core_input={"qkv", "a", "b"}, post_conv={"qkv"}, core_output={"recurrent"})
            frames = {}
            for arm, panel in paths:
                frame = read(panel / "observer" / f"next-wire-gdn2-rank-{rank}.json")
                if (frame["rank"] != rank or frame["step"] != first["producers"][arm]["step"]
                        or {site: set(fields) for site, fields in frame["stages"].items()} != expected):
                    raise ValueError(f"incomplete GDN2 state or operation trace for {arm}, rank {rank}")
                frames[arm] = frame
            ranks[rank]["gdn2"] = frames
            ranks[rank]["gdn2_differences"] = {
                site: sorted(field for field in fields if frames["solo"]["stages"][site][field]
                             != frames["mixed"]["stages"][site][field])
                for site, fields in expected.items()
            }
    return dict(solo=solo.parent.name, mixed=mixed.parent.name, frozen_wire_and_scores_exact=True, ranks=ranks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--prefix-arm", choices=("solo", "mixed"),
                        help="validate an explicitly bounded resident prefix instead of the full matrix")
    parser.add_argument("--successor", action="store_true")
    parser.add_argument("--compare-mixed-panel", type=Path)
    parser.add_argument("--original-solo", type=Path)
    parser.add_argument("--original-mixed", type=Path)
    parser.add_argument("--decoder-receipt", type=Path)
    parser.add_argument("--block2", action="store_true")
    parser.add_argument("--gdn2", action="store_true")
    args = parser.parse_args()
    if args.compare_mixed_panel:
        if args.prefix_arm or args.successor:
            parser.error("paired successor comparison selects both prefix arms automatically")
        if bool(args.original_solo) != bool(args.original_mixed):
            parser.error("provide both original panels for next packet comparison")
        if args.decoder_receipt:
            if not args.original_solo:
                parser.error("decoder comparison requires both original panels and the paired receipt")
            result = compare_next_decoder(args.panel, args.compare_mixed_panel, args.original_solo,
                                          args.original_mixed, args.decoder_receipt, block2=args.block2 or args.gdn2, gdn2=args.gdn2)
        else:
            result = compare_successor_wire(args.panel, args.compare_mixed_panel, next_wire=bool(args.original_solo),
                                            original_solo=args.original_solo, original_mixed=args.original_mixed)
    else:
        result = assess(args.panel, prefix_arm=args.prefix_arm, successor=args.successor)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
