"""Verify sealed HC-up receipts and locate remaining divergence."""
import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines


SITES = {
    "layer3-attention": "attention-family-layer3",
    "layer4-mlp": "mlp-family-layer4",
}


def check_frozen_inputs(site, candidate, frozen):
    """Ignore optional raw file locations while checking all available evidence."""
    if site == "layer4-mlp":
        stages = ["combine-combined", "combine-normalized", "combine-down",
                  "combine-silu", "combine-up", "combine-output"]
        if [row["stage"] for row in candidate] != stages:
            raise ValueError("incomplete or unordered layer-four MLP trace")
    cutoff = next(i for i, row in enumerate(candidate) if row["stage"] == "combine-up")
    for row, control in zip(candidate[:cutoff + 1], frozen[:cutoff + 1], strict=True):
        comparable = {key: value for key, value in control.items() if key != "replay"}
        current = {key: value for key, value in row.items() if key != "replay"}
        if current != comparable:
            raise ValueError(f"pre-intervention control differs at {row['stage']}")
        if "replay" in row:
            captured = row["replay"]
            expected = control["replay"]
            if any(captured[key] != expected[key] for key in ("sha256", "shape", "focal_start")):
                raise ValueError(f"raw operand differs at {row['stage']}")


def assess(run, frozen, *, site="layer3-attention"):
    from assess_grouped_wire import comparisons

    observations = run / "observations"
    prefix = f"hc-up-{site}"
    family = SITES[site]
    ranks = []
    grouped = None
    for rank in (0, 1):
        plan = json.loads((observations / f"{prefix}-plan-rank-{rank}.json").read_text())
        plans = {arm["rows"]: arm for arm in plan["full_intervention_plan"]}
        captures = read_lines(run, f"mixed-boundary-rank-{rank}.jsonl")
        geometry = tuple(row["rows"] for row in captures[::280])
        if (len(captures) != 1680 or geometry[:3] != (2164,) * 3
                or plan["rank"] != rank or set(plans) != {2164, 2292}):
            raise ValueError(f"rank {rank} has an invalid sealed cohort")
        matched = tuple(i for i in range(3, 6) if geometry[i] == 2292)
        if len(matched) < 2 or (grouped is not None and grouped != matched):
            raise ValueError("insufficient or rank-skewed mixed captures")
        grouped = matched
        receipts = read_lines(run, f"{prefix}-intervention-rank-{rank}.jsonl")
        expected = []
        for rows in geometry:
            if rows == 2168:
                continue
            arm = plans[rows]
            expected.append(dict(rank=rank, rows=rows, start=arm["start"],
                                 updated_words=len(arm["updates"]),
                                 stock_gate_sha256=arm["gate_sha256"],
                                 canonical_gate_sha256=arm["expected_gate_sha256"]))
        if receipts != expected:
            raise ValueError(f"rank {rank} failed sealed word readback")
        name = f"{family}-rank-{rank}.jsonl"
        attention = read_lines(run, name)
        control = read_lines(frozen, name)
        if len(control) != len(attention):
            raise ValueError("frozen trace extent differs")
        width, remainder = divmod(len(attention), 6)
        if remainder or not width:
            raise ValueError(f"rank {rank} has incomplete {site} observation")
        repeats = []
        for i in (*range(3), *matched):
            group = attention[i * width:(i + 1) * width]
            if any(row["rows"] != geometry[i] or row["rank"] != rank for row in group):
                raise ValueError(f"rank {rank} has mismatched capture geometry")
            prior = control[i * width:(i + 1) * width]
            check_frozen_inputs(site, group, prior)
            delta = {a["stage"]: len(compare_history(a, b, span=2164))
                     for a, b in zip(attention[:width], group, strict=True)}
            if len(delta) != width:
                raise ValueError(f"duplicate {site} stage")
            repeats.append({"sample": i, "rows": geometry[i], "changed_blocks": delta})
        ranks.append({"rank": rank, "batch_rows": geometry, "repeats": repeats})

    solo = json.loads((run / "solo/0.json").read_text())["focal"]
    wire = []
    for index in grouped:
        focal = json.loads((run / "grouped" / f"{index - 3}.json").read_text())["focal"]
        current = json.loads((run / "grouped" / f"{index - 3}.json").read_text())
        control = json.loads((frozen / "grouped" / f"{index - 3}.json").read_text())
        wire.append({"sample": index, "focal": comparisons([(solo, focal)])[0],
                     "peer_vs_frozen": comparisons([(control["peer"], current["peer"])])[0]})
    return {"ranks": ranks, "focal_wire": wire, "full_grouped_repeat_count": len(grouped)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--site", choices=SITES, default="layer3-attention")
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, site=args.site), indent=2))
