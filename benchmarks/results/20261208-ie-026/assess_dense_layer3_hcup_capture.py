"""Verify dense Qwen4 HC-up capture against the frozen serving observer."""

import argparse
import hashlib
import json
from pathlib import Path

from assess_dense_layer3_qsa_family import assess as assess_qsa, compare_history, groups
from replay_qwen4_attention_hc_up import digest, exact_adjudication, frames, load_weight


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def assess(run, frozen, probe_off, *, model=None, site="layer3-attention"):
    label, family = site.split("-", 1)
    layer = int(label.removeprefix("layer"))
    boundary = assess_qsa(run, probe_off)
    if boundary["primary_witnesses"] != assess_qsa(frozen, probe_off)["primary_witnesses"]:
        raise ValueError("Raw capture changed the authenticated QSA witness")
    root, control = run / "observations", frozen / "observations"
    ranks = []
    weight = load_weight(model, site) if model else None
    for rank in (0, 1):
        name = f"{family}-family-layer{layer}-rank-{rank}.jsonl"
        captured = read_rows(root / name)
        immutable = [{k: value for k, value in row.items() if k != "replay"} for row in captured]
        family_deltas = []
        if family == "mlp":
            stages = ("combine-combined", "combine-normalized", "combine-down",
                      "combine-silu", "combine-up", "combine-output")
            panels = groups(immutable, len(stages))
            decoder = groups(read_rows(root / f"mixed-boundary-rank-{rank}.jsonl"), 280)
            for wave, (panel, block) in enumerate(zip(panels, decoder, strict=True)):
                boundary_row = next(e for e in block if (e["layer"], e["stage"]) == (layer, "mlp-input"))
                if tuple(row["stage"] for row in panel) != stages or panel[-1]["history"] != boundary_row["history"]:
                    raise ValueError(f"MLP combine does not match frozen decoder rank {rank} wave {wave}")
                if wave in (4, 5):
                    changes = {a["stage"]: len(compare_history(a, b, span=2164))
                               for a, b in zip(panels[0], panel, strict=True)}
                    first = next((stage for stage, count in changes.items() if count), None)
                    if first != "combine-up" and (site != "layer5-mlp" or model is not None):
                        raise ValueError(f"MLP divergence precedes up projection: {first}")
                    report = {"wave": wave, "changed_blocks": changes}
                    if site == "layer5-mlp":
                        report["first_difference"] = first
                    family_deltas.append(report)
        elif immutable != read_rows(control / name):
            raise ValueError(f"Raw capture changed layer-{layer} attention HC boundaries on rank {rank}")
        qsa = f"qsa-family-layer3-rank-{rank}.jsonl"
        if read_rows(root / qsa) != read_rows(control / qsa):
            raise ValueError(f"Raw capture changed QSA boundaries on rank {rank}")
        group = frames(root, rank, site=site)
        geometry = [(rows, start) for rows, start, _, _ in group]
        if geometry != [(2164, 0)] * 3 + [(2168, 4)] + [(2292, 128)] * 2:
            raise ValueError(f"Unexpected packed capture geometry on rank {rank}: {geometry}")
        silu = [row for row in captured if row["stage"] == "combine-silu"]
        for (_, start, packed, _), row in zip(group, silu, strict=True):
            bounds = [(block["start"], block["stop"]) for block in row["history"]]
            expected = [(x, min(x + 64, 2164)) for x in range(0, 2164, 64)]
            if bounds != expected:
                raise ValueError(f"Incomplete SiLU history on rank {rank}")
            for block in row["history"]:
                left, right = start + block["start"], start + block["stop"]
                if hashlib.sha256(packed[left * 512:right * 512]).hexdigest() != block["sha256"]:
                    raise ValueError(f"Packed SiLU history differs on rank {rank} at row {left}")
        held_out = group[3]
        _, held_start, held_packed, _ = held_out
        held_out_equal = held_packed[held_start * 512:(held_start + 2164) * 512] == group[0][2]
        if held_out_equal:
            raise ValueError(f"Short-peer negative control did not change the inputs on rank {rank}")
        exact = ({
            "weight_sha256": digest(weight),
            "exact_reference": exact_adjudication(group[:3] + group[4:], weight),
        } if weight is not None else {})
        ranks.append({
            **exact,
            "held_out_geometry": held_out[0],
            "held_out_operand_equal": held_out_equal,
            "rank": rank,
            "geometry": geometry,
            **({"mlp_family_deltas": family_deltas} if family_deltas else {}),
            "frozen_attention_records": len(immutable),
            "frozen_qsa_records": len(read_rows(control / qsa)),
            "capture_manifest_sha256": hashlib.sha256((root / name).read_bytes()).hexdigest(),
            "retained_bytes": sum(len(inp) + len(out) for _, _, inp, out in group),
        })
    return {"run": run.name, "frozen": frozen.name, "probe_off": probe_off.name, "site": site,
            "exact_full_wires": boundary["exact_full_wires"], "ranks": ranks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("probe_off", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--site", choices=("layer3-attention", "layer4-attention", "layer4-mlp", "layer5-attention", "layer5-mlp"), default="layer3-attention")
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, args.probe_off, model=args.model, site=args.site), indent=2))
