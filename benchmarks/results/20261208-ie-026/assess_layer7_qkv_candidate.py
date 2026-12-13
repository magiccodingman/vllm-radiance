"""Verify the sealed dense QKV substitution and identify remaining divergence."""

import argparse
import json
from pathlib import Path

from assess_layer7_qsa_capture import FUSED, ROWS, compare_history, groups, read_lines
from assess_grouped_wire import comparisons


def panel(run, rank, stem, width):
    return groups(read_lines(run, f"{stem}-rank-{rank}.jsonl"), width)


def assess(run, frozen, *, layer=7):
    def response(root, wave):
        lane = "solo" if wave < 3 else "grouped"
        return json.loads((root / lane / f"{wave % 3}.json").read_bytes())

    if (run / "grouped/0.json").read_bytes() != (frozen / "grouped/0.json").read_bytes():
        raise ValueError("Short-peer control wire changed")
    ranks = {}
    for rank in (0, 1):
        reads = read_lines(run, f"layer{layer}-qkv-candidate-rank{rank}.jsonl")
        plans = {rows: json.loads((run / "observations" /
                                  f"layer{layer}-qkv-plan-rank{rank}-m{rows}.json").read_bytes())
                 for rows in (2164, 2292)}
        expected = [rows for rows in ROWS if rows != 2168]
        if [v["rows"] for v in reads] != expected:
            raise ValueError(f"Incomplete QKV readback on rank {rank}")
        for v in reads:
            p = plans[v["rows"]]
            if (v["rank"], v["start"], v["canonical_sha256"]) != (
                rank, p["focal_start"], p["canonical_sha256"]
            ) or v["after"] != p["canonical_sha256"] or bool(v["peer_sha256"]) != bool(v["start"]):
                raise ValueError(f"Invalid QKV readback on rank {rank}")
        before = panel(frozen, rank, "mixed-boundary", 280)
        after = panel(run, rank, "mixed-boundary", 280)
        qsa_before = panel(frozen, rank, f"qsa-family-layer{layer}", len(FUSED))
        qsa_after = panel(run, rank, f"qsa-family-layer{layer}", len(FUSED))
        if (after[0] != after[1] or after[0] != after[2] or after[4] != after[5]
                or qsa_after[0] != qsa_after[1] or qsa_after[0] != qsa_after[2]
                or qsa_after[4] != qsa_after[5]):
            raise ValueError(f"Within-geometry candidate traces changed on rank {rank}")
        cases = []
        for wave, (a, b, q0, q1, rows) in enumerate(zip(
            before, after, qsa_before, qsa_after, ROWS, strict=True
        )):
            cutoff = next(i for i, row in enumerate(b)
                          if (row["layer"], row["stage"]) == (layer, "attention-output"))
            if wave == 3:
                if a != b or q0 != q1:
                    raise ValueError(f"Short-peer boundary changed on rank {rank}")
                continue
            if a[:cutoff] != b[:cutoff] or q0[:2] != q1[:2]:
                raise ValueError(f"Pre-QKV witness changed on rank {rank} wave {wave}")
            if [row["stage"] for row in q1] != list(FUSED) or any(
                (row["rank"], row["layer"], row["rows"]) != (rank, layer, rows) for row in q1
            ):
                raise ValueError(f"Invalid QSA stage order on rank {rank} wave {wave}")
            if wave < 4:
                continue
            diffs = {solo["stage"]: len(compare_history(solo, mixed, span=2164))
                     for solo, mixed in zip(qsa_after[0], q1, strict=True)}
            if diffs["input"] or diffs["effective-qkv"]:
                raise ValueError(f"Certified QKV did not equalize rank {rank} wave {wave}")
            later = next(
                ({"layer": mixed["layer"], "stage": mixed["stage"]}
                 for solo, mixed in zip(after[0][cutoff:], b[cutoff:], strict=True)
                 if solo["row_sha256"] != mixed["row_sha256"] or
                 solo.get("history") != mixed.get("history")),
                None,
            )
            cases.append({"wave": wave, "qsa_changed_blocks": diffs, "first_later_sampled_boundary": later})
        ranks[str(rank)] = {"readbacks": len(reads), "primary_mixed": cases}
    if (any(response(run, wave) != response(run, 0) for wave in (1, 2))
            or response(run, 4) != response(run, 5)):
        raise ValueError("Within-geometry candidate responses changed")
    wires = [
        {"wave": i,
         "peer": comparisons([(response(frozen, i)["peer"], response(run, i)["peer"])])[0],
         "focal": comparisons([(response(run, 0)["focal"], response(run, i)["focal"])])[0],
         "frozen_focal": comparisons([(response(frozen, 0)["focal"], response(frozen, i)["focal"])])[0],
         "candidate_vs_frozen": comparisons([(response(frozen, i)["focal"], response(run, i)["focal"])])[0]}
        for i in (4, 5)
    ]
    for wave in wires:
        if response(frozen, wave["wave"])["peer"] != response(run, wave["wave"])["peer"]:
            raise ValueError(f"Grouped peer wire changed in wave {wave['wave']}")
        peer = wave["peer"]
        if not all(peer[k] for k in ("exact_tokens", "exact_text", "exact_finish", "exact_top")) or peer["changed_selected"]:
            raise ValueError(f"Grouped peer output changed in wave {wave['wave']}")
    return {"run": run.name, "frozen": frozen.name, "held_out_wire_exact": True,
            "ranks": ranks, "wire": wires}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--layer", type=int, choices=(7, 11), default=7)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, layer=args.layer), indent=2))
