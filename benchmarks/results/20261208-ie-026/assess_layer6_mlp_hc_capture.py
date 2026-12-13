"""Authenticate layer-six MLP combine stages and retained HC-up operands."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_layer3_qsa_family import groups
from assess_layer5_staged_live import SCHEDULE
from replay_qwen4_attention_hc_up import frames


STAGES = ("combine-combined", "combine-normalized", "combine-down", "combine-silu", "combine-up", "combine-output")


def assess(run, frozen):
    for arm in ("solo", "grouped"):
        for repeat in range(3):
            name = Path(arm) / f"{repeat}.json"
            if (run / name).read_bytes() != (frozen / name).read_bytes():
                raise ValueError(f"MLP capture changed frozen response {name}")
    ranks = []
    for rank in (0, 1):
        for stem in ("mixed-boundary", "layer6-mixed-gdn", "layer6-gdn-qkvz-intervention"):
            name = f"{stem}-rank-{rank}.jsonl"
            if read_lines(run, name) != read_lines(frozen, name):
                raise ValueError(f"MLP capture changed frozen trace {name}")
        decoder = groups(read_lines(run, f"mixed-boundary-rank-{rank}.jsonl"), 280)
        name = f"mlp-family-layer6-rank-{rank}.jsonl"
        events = [{k: v for k, v in row.items() if k != "replay"} for row in read_lines(run, name)]
        panels = groups(events, len(STAGES))
        capture = frames(run / "observations", rank, site="layer6-mlp")
        if [arm[:2] for arm in capture] != list(SCHEDULE):
            raise ValueError("MLP replay operand geometry changed")
        waves = []
        for wave, (panel, block, (rows, _)) in enumerate(zip(panels, decoder, SCHEDULE, strict=True)):
            if (tuple(row["stage"] for row in panel) != STAGES
                    or any((row["rank"], row["layer"], row["rows"]) != (rank, 6, rows) for row in panel)):
                raise ValueError("MLP combine stage sequence or owner changed")
            boundary = next(row for row in block if (row["layer"], row["stage"]) == (6, "mlp-input"))
            if panel[-1]["history"] != boundary["history"]:
                raise ValueError("captured combine output differs from the decoder MLP input")
            changed = {a["stage"]: len(compare_history(a, b, span=2164))
                       for a, b in zip(panels[0], panel, strict=True)}
            first = next((key for key, count in changed.items() if count), None)
            waves.append({"wave": wave, "rows": rows, "first_difference": first, "changed_blocks": changed})
        if panels[0] != panels[1] or panels[0] != panels[2] or panels[4] != panels[5]:
            raise ValueError("MLP combine stage history did not repeat")
        root = run / "observations"
        ranks.append({"rank": rank, "waves": waves,
                      "trace_sha256": sha256((root / name).read_bytes()).hexdigest(),
                      "retained_bytes": sum(len(operand) + len(output) for _, _, operand, output in capture)})
    return {"run": run.name, "frozen": frozen.name, "wires_exact": 6, "ranks": ranks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen), indent=2))
