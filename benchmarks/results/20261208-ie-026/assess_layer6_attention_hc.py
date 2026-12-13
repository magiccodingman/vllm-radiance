"""Locate the first divergent layer-six attention HyperConnection stage."""

import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_layer6_attention_history import assess as assess_attention
from dense_layer2_moe_capture import ROWS


OPERANDS = ("entry", "pending-output", "pending-injection")
DECOMPOSED = ("combine-combined", "combine-normalized", "combine-down",
              "combine-silu", "combine-up", "combine-output")
FUSED = ("combine-fused-route",)



def verify_handoff(run, frozen, layer):
    for lane in ("solo", "grouped"):
        for repeat in range(3):
            path = Path(lane) / f"{repeat}.json"
            if (run / path).read_bytes() != (frozen / path).read_bytes():
                raise ValueError("attention observer changed a frozen response")
    proof = {"run": run.name, "frozen": frozen.name, "wires_exact": 6, "ranks": []}
    for rank in (0, 1):
        upstream = layer - 1
        upstream_attention = (f"qsa-family-layer{upstream}-rank-{rank}.jsonl" if layer in (8, 12)
                              else f"layer{10 if layer == 11 else 9}-mixed-gdn-rank-{rank}.jsonl")
        for leaf in (f"layer{upstream}-moe-rank-{rank}.jsonl",
                     f"layer{upstream}-moe-projection-intervention-rank-{rank}.jsonl",
                     upstream_attention):
            if read_lines(run, leaf) != read_lines(frozen, leaf):
                raise ValueError("attention observer changed the preceding handoff")
        leaf = f"mixed-boundary-rank-{rank}.jsonl"
        current = read_lines(run, leaf)
        previous = read_lines(frozen, leaf)
        comparable = [
            {key: value for key, value in row.items() if key != "history"}
            if row["layer"] == layer and (layer != 9 or row["stage"] not in
                                          ("attention-input", "attention-output"))
            else row for row in current
        ]
        if comparable != previous:
            raise ValueError("attention observer changed frozen decoder boundaries")
        output = [row for row in current if (row["layer"], row["stage"]) == (layer, "attention-input")]
        if len(output) != len(ROWS) or any(len(row["history"]) != 34 for row in output):
            raise ValueError("incomplete full attention input history")
        proof["ranks"].append({"rank": rank, "attention_input": output})
    return proof


def assess(run, frozen, *, trace_control=None, layer=6, retain=False):
    if layer in (8, 9, 10, 11, 12):
        proof = verify_handoff(run, frozen, layer)
    elif layer == 7:
        from assess_layer6_7_boundary_history import assess as assess_boundary
        proof = assess_boundary(run, frozen)
    elif layer == 6:
        proof = assess_attention(run, frozen)
    else:
        raise ValueError("unsupported attention HyperConnection layer")
    for rank, result in enumerate(proof["ranks"]):
        trace = f"attention-family-layer{layer}-rank-{rank}.jsonl"
        panels = []
        for record in read_lines(run, trace):
            if record["stage"] == "entry":
                panels.append([])
            panel = panels[-1]
            wave = len(panels) - 1
            if wave >= len(ROWS) or (record["layer"], record["rank"], record["rows"]) != (layer, rank, ROWS[wave]):
                raise ValueError("layer-six HC trace has unexpected rank, layer, or geometry")
            panel.append({key: value for key, value in record.items() if key != "replay"})
        if len(panels) != len(ROWS):
            raise ValueError("incomplete layer-six HC trace")
        if trace_control is not None:
            if [record for panel in panels for record in panel] != read_lines(trace_control, trace):
                raise ValueError("operand retention changed the attention HC trace")
        if retain or trace_control is not None:
            from replay_qwen4_attention_hc_up import frames

            result["operand_capture_shapes"] = [
                [rows, start] for rows, start, _, _ in frames(run / "observations", rank, f"layer{layer}-attention")
            ]
        layouts = [tuple(record["stage"] for record in panel) for panel in panels]
        if any(layout not in (OPERANDS + DECOMPOSED, OPERANDS + FUSED) for layout in layouts):
            raise ValueError(f"unexpected layer-six HC stage order: {layouts!r}")
        if panels[0] != panels[1] or panels[0] != panels[2] or panels[4] != panels[5]:
            raise ValueError("layer-six HC trace was not repeatable within geometry")
        if layer in (8, 9, 10, 11, 12):
            output = result.pop("attention_input")
            for panel, expected in zip(panels, output, strict=True):
                if panel[-1]["stage"] == "combine-output" and panel[-1]["history"] != expected["history"]:
                    raise ValueError("combine output differs from the decoder attention input")
        result["hc_waves"] = []
        for wave, panel in enumerate(panels):
            by_stage = {record["stage"]: record for record in panel}
            changed = {record["stage"]: compare_history(record, by_stage[record["stage"]], span=2164)
                       for record in panels[0] if record["stage"] in by_stage}
            result["hc_waves"].append({
                "wave": wave,
                "path": "fused" if layouts[wave][-1] == FUSED[-1] else "decomposed",
                "changed_ranges_vs_solo": changed,
                "first_observed_difference": next((stage for stage, ranges in changed.items() if ranges), None),
            })
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--trace-control", type=Path)
    parser.add_argument("--layer", type=int, choices=(6, 7, 8, 9, 10, 11, 12), default=6)
    parser.add_argument("--retain", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, trace_control=args.trace_control,
                            layer=args.layer, retain=args.retain), indent=2))
