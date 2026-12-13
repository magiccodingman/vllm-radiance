"""Authenticate the layer-five MoE panel against the staged MLP candidate."""

import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_layer3_qsa_family import groups as decoder_waves
from assess_layer5_staged_live import SCHEDULE
from verify_layer0_moe_operands import groups, verify_layer4_groups, verify_operand


PROJECTIONS = ("router", "shared-down_proj", "shared-gate")


def assess(capture, frozen, *, layer=5):
    if layer not in (5, 6, 7, 8, 9, 10, 11, 12):
        raise ValueError("unsupported late-layer MoE capture")
    for arm in ("solo", "grouped"):
        for repeat in range(3):
            path = Path(arm) / f"{repeat}.json"
            if (capture / path).read_bytes() != (frozen / path).read_bytes():
                raise ValueError(f"MoE capture changed frozen response: {path}")
    root = capture / "observations"
    ranks = []
    for rank in (0, 1):
        trace = f"mixed-boundary-rank-{rank}.jsonl"
        decoder = read_lines(capture, trace)
        if decoder != read_lines(frozen, trace):
            raise ValueError("MoE capture changed frozen decoder trace")
        if layer in (7, 11):
            for trace in (f"qsa-family-layer{layer}-rank-{rank}.jsonl",
                          f"layer{layer}-qkv-candidate-rank{rank}.jsonl"):
                if read_lines(capture, trace) != read_lines(frozen, trace):
                    raise ValueError("MoE observer changed preceding QSA evidence")
        if layer in (8, 9, 10, 12):
            for stem in (f"layer{layer}-mixed-gdn", f"layer{layer}-gdn-qkvz-intervention"):
                trace = f"{stem}-rank-{rank}.jsonl"
                if read_lines(capture, trace) != read_lines(frozen, trace):
                    raise ValueError("MoE observer changed preceding GDN evidence")
        cells = groups(capture, rank, layer=layer)
        if verify_layer4_groups(cells, rank) != [rows for rows, _ in SCHEDULE]:
            raise ValueError("layer-five MoE geometry changed")
        weights = {}
        for stage in PROJECTIONS:
            path = root / f"layer{layer}-moe-weight-{stage}-rank-{rank}.json"
            if path.is_symlink() or path.stat().st_mode & 0o077 or not 0 < path.stat().st_size <= 8192:
                raise ValueError("layer-five weight receipt has invalid custody")
            record = json.loads(path.read_bytes())
            if record["rank"] != rank or record["stage"] != stage:
                raise ValueError("layer-five MoE weight belongs to a different projection")
            weights[stage] = record
        if layer in (6, 7, 8, 9, 10, 11, 12):
            for left, right in ((0, 1), (0, 2), (4, 5)):
                if any(record["history"] != cells[right][name]["history"]
                       for name, record in cells[left].items()):
                    raise ValueError("MoE projection history changed within a geometry")
        waves = []
        for wave, (cell, block, (rows, start)) in enumerate(
            zip(cells, decoder_waves(decoder, 280), SCHEDULE, strict=True)
        ):
            router = verify_operand(capture, rank, wave, cell["router-input"], prefix=f"layer{layer}-moe")
            down = verify_operand(capture, rank, wave, cell["shared-down_proj-input"], prefix=f"layer{layer}-moe")
            if (router["focal_start"] != start or down["focal_start"] != start
                    or cell["shared-gate-input"]["packed_sha256"] != router["sha256"]):
                raise ValueError("layer-five MoE operand placement or shared gate input changed")
            expected = next(row for row in block if (row["layer"], row["stage"]) == (layer, "mlp-input"))
            if expected["history"] != cell["router-input"]["history"]:
                raise ValueError("router operand differs from decoder MLP input")
            if layer in (6, 7, 8, 9, 10, 11, 12):
                output = next(row for row in block if (row["layer"], row["stage"]) == (layer, "mlp-output"))
                if output["history"] != cell["final-output"]["history"]:
                    raise ValueError("MoE output differs from the decoder MLP output")
            differences = {stage: len(compare_history(cells[0][stage], record, span=2164))
                           for stage, record in cell.items()}
            if wave in (4, 5) and differences["router-input"]:
                raise ValueError("matched layer-five router input is unequal")
            waves.append({"wave": wave, "rows": rows, "changed_blocks_vs_solo": differences,
                          "router_operand": router, "shared_down_operand": down})
        ranks.append({"rank": rank, "weights": weights, "waves": waves})
    return {"capture": capture.name, "probe_off": frozen.name, "exact_wires": 6,
            "exact_decoder_traces": 2, "layer": layer, "ranks": ranks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--layer", type=int, choices=(5, 6, 7, 8, 9, 10, 11, 12), default=5)
    args = parser.parse_args()
    print(json.dumps(assess(args.capture, args.frozen, layer=args.layer), indent=2))
