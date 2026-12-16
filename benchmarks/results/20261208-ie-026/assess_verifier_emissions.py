"""Join frozen synthetic API token positions to guarded verifier packet emissions."""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def assess(panel, *, prefix_arm=None):
    wire = read(panel / "on-positions.json")
    observer = panel / "observer"
    frames = []
    matches = {}
    expected_history = {}
    for path in sorted(observer.glob("target-verifier-rank-*.json")):
        verifier = read(path)
        rank, step, slot = (verifier[name] for name in ("rank", "step", "slot"))
        packet = read(observer / f"packet-rank-{rank}-step-{step:03}.json")
        a, b = packet["query_starts"][slot:slot + 2]
        positions = packet["positions"][a:b]
        checkpoint = packet["computed_tokens_host"][slot]
        if (verifier["owner"] != packet["owners"][slot] or positions != verifier["query_positions"]
                or b - a != 4 or checkpoint not in (49, 53)):
            raise ValueError("verifier capture lost its focal ownership or geometry")
        candidates = ("paired_first" if slot == 1 else "paired_reversed",) if len(packet["owners"]) == 2 else (
            "solo_before", "solo_after",
        )
        emitted = verifier["emitted_token_sha256"]
        if len(emitted) != verifier["sampled_count"]:
            raise ValueError("verifier emission count changed")
        placements = {}
        for wave in candidates:
            rows = wire[wave]["transaction-retry"]
            ordinal = [
                [row["query_position"] for row in rows[i:i + len(emitted)]]
                for i in range(len(rows) - len(emitted) + 1)
                if [row["token_id"] for row in rows[i:i + len(emitted)]] == emitted
                and rows[i]["query_position"] in positions
            ]
            placements[wave] = ordinal
        geometry = (rank, checkpoint, len(packet["owners"]), slot)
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
    if matches != wanted:
        raise ValueError("incomplete staged verifier packet matrix")
    return {"same_scheduled_input_by_checkpoint": {
        checkpoint: len(hashes) == 1 for checkpoint, hashes in expected_history.items()
    }, "frames": frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--prefix-arm", choices=("solo", "mixed"),
                        help="validate an explicitly bounded resident prefix instead of the full matrix")
    args = parser.parse_args()
    print(json.dumps(assess(args.panel, prefix_arm=args.prefix_arm), indent=2))


if __name__ == "__main__":
    main()
