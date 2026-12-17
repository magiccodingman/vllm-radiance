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


def assess(panel, *, prefix_arm=None, successor=False):
    if successor and prefix_arm is None:
        raise ValueError("successor attribution requires the sealed prefix arm")
    wire = read(panel / "on-positions.json")
    observer = panel / "observer"
    frames = []
    matches = {}
    expected_history = {}
    successors = {}
    for path in sorted(observer.glob("target-verifier-rank-*.json")):
        verifier = read(path)
        rank, step, slot = (verifier[name] for name in ("rank", "step", "slot"))
        packet = read(observer / f"packet-rank-{rank}-step-{step:03}.json")
        a, b = packet["query_starts"][slot:slot + 2]
        positions = packet["positions"][a:b]
        checkpoint = packet["computed_tokens_host"][slot]
        is_successor = successor and packet.get("successor_slot") == slot
        width = 1 + packet["proposed_drafts"][slot] if is_successor else 4
        if (verifier["owner"] != packet["owners"][slot] or positions != verifier["query_positions"]
                or b - a != width or (not is_successor and checkpoint not in (49, 53))):
            raise ValueError("verifier capture lost its focal ownership or geometry")
        placement_packet, placement_slot = packet, slot
        if is_successor:
            placement_packet = read(observer / f"packet-rank-{rank}-step-{step - 1:03}.json")
            placement_slot = placement_packet["owners"].index(verifier["owner"])
            if (rank in successors or placement_packet["computed_tokens_host"][placement_slot] != 53
                    or positions != list(range(53, 53 + width))):
                raise ValueError("invalid sealed successor lineage")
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
        geometry = (rank, checkpoint, len(packet["owners"]), slot)
        if is_successor:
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
    if matches != wanted:
        raise ValueError("incomplete staged verifier packet matrix")
    return {"same_scheduled_input_by_checkpoint": {
        checkpoint: len(hashes) == 1 for checkpoint, hashes in expected_history.items()
    }, "frames": frames}


def compare_successor_wire(solo, mixed):
    """Identify the first divergent wire position and its verified producer."""
    by_arm = {}
    for name, panel, wave in (("solo", solo, "solo_before"), ("mixed", mixed, "paired_first")):
        captures = assess(panel, prefix_arm=name, successor=True)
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
    return dict(solo=solo.parent.name, mixed=mixed.parent.name,
                exact_prefix=[row["position"] for row in compared[:first_difference]],
                first_divergent_wire=compared[first_difference] if first_difference < len(compared) else None,
                compared=compared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--prefix-arm", choices=("solo", "mixed"),
                        help="validate an explicitly bounded resident prefix instead of the full matrix")
    parser.add_argument("--successor", action="store_true")
    parser.add_argument("--compare-mixed-panel", type=Path)
    args = parser.parse_args()
    if args.compare_mixed_panel:
        if args.prefix_arm or args.successor:
            parser.error("paired successor comparison selects both prefix arms automatically")
        result = compare_successor_wire(args.panel, args.compare_mixed_panel)
    else:
        result = assess(args.panel, prefix_arm=args.prefix_arm, successor=args.successor)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
