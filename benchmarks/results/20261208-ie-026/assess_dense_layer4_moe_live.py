"""Verify the dense layer-four MoE correction and locate downstream divergence."""

import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_grouped_wire import comparisons
from assess_layer3_4_handoff import verify_moe_readback
from assess_layer3_qsa_family import groups

ROWS = (2164, 2164, 2164, 2168, 2292, 2292)
PROJECTIONS = {"router", "shared-down_proj", "shared-gate"}


def assess(run, frozen):
    if (run / "grouped/0.json").read_bytes() != (frozen / "grouped/0.json").read_bytes():
        raise ValueError("Short-peer wire changed")
    by_rank = {}
    for rank in (0, 1):
        receipts = verify_moe_readback(run, rank, ROWS, dense=True, layer=4)
        name = f"mixed-boundary-rank-{rank}.jsonl"
        control, decoder = [groups(read_lines(d, name), 280) for d in (frozen, run)]
        for wave, (prior, live, rows) in enumerate(zip(control, decoder, ROWS, strict=True)):
            if any(e["rows"] != rows or e["rank"] != rank for e in live):
                raise ValueError("Decoder ownership or geometry changed")
            for a, b in zip(prior, live, strict=True):
                key = b["layer"], b["stage"]
                value = {k: v for k, v in b.items() if k != "history" or k in a}
                if wave != 3 and key == (4, "mlp-output"):
                    break
                if a != value:
                    raise ValueError(f"Frozen decoder boundary changed at {key}, rank {rank} wave {wave}")
        name = f"layer4-moe-rank-{rank}.jsonl"
        before, after = [[r for r in read_lines(d, name) if r["stage"] in PROJECTIONS]
                         for d in (frozen, run)]
        if len(before) != 18 or before != after:
            raise ValueError(f"Pre-correction stock projections or shared gate changed on rank {rank}")
        panels = groups(read_lines(run, name), 7)
        layer5 = groups(read_lines(run, f"attention-family-layer5-rank-{rank}.jsonl"), 6)
        if len(panels) != len(ROWS) or len(layer5) != len(ROWS):
            raise ValueError("Incomplete MoE or next-layer panel")
        details = []
        for wave in (4, 5):
            branch = {a["stage"]: len(compare_history(a, b, span=2164))
                      for a, b in zip(panels[0], panels[wave], strict=True)}
            if any(branch[k] for k in ("shared-output", "experts-output", "final-output")):
                raise ValueError(f"Live expert outputs remain unequal on rank {rank} wave {wave}")
            successor = {a["stage"]: len(compare_history(a, b, span=2164))
                         for a, b in zip(layer5[0], layer5[wave], strict=True)}
            decoder_delta = {
                f'{a["layer"]}:{a["stage"]}': len(compare_history(a, b, span=2164))
                for a, b in zip(decoder[0], decoder[wave], strict=True)
                if a["layer"] in (4, 5) and "history" in a
            }
            details.append({"wave": wave, "moe_changed_blocks": branch, "layer5_combine_changed_blocks": successor,
                            "decoder_changed_blocks": decoder_delta,
                            "first_decoder_difference": next((k for k, n in decoder_delta.items() if n), None)})
        by_rank[str(rank)] = {"readbacks": len(receipts), "primary": details}
    solo = json.loads((run / "solo/0.json").read_bytes())["focal"]
    wire = []
    for wave in (4, 5):
        name = Path("grouped") / f"{wave - 3}.json"
        before, after = [json.loads((d / name).read_bytes()) for d in (frozen, run)]
        peer = comparisons([(before["peer"], after["peer"])])[0]
        if peer["changed_selected"] or not all(peer[f"exact_{k}"] for k in ("tokens", "text", "finish", "top")):
            raise ValueError(f"Grouped peer changed in wave {wave}")
        wire.append({"wave": wave, "peer": peer, "focal": comparisons([(solo, after["focal"])])[0]})
    return {"run": run.name, "frozen": frozen.name, "ranks": by_rank, "wire": wire,
            "held_out_wire_exact": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen), indent=2))
