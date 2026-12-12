"""Locate full-history divergence after corrected layer-three QSA."""
import argparse
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_layer3_qsa_family import groups


def assess(run, frozen):
    result = []
    for rank in (0, 1):
        filename = f"mixed-boundary-rank-{rank}.jsonl"
        decoder = groups(read_lines(run, filename), 280)
        reference = {block[0]["rows"]: block for block in groups(read_lines(frozen, filename), 280)}
        if len(decoder) != 6 or [block[0]["rows"] for block in decoder[:3]] != [2164] * 3:
            raise ValueError("invalid decoder cohort")
        families = {}
        for name in ("mlp-family-layer3", "layer3-moe", "attention-family-layer4"):
            records = read_lines(run, f"{name}-rank-{rank}.jsonl")
            width = len(records) // len(decoder)
            panels = groups(records, width)
            if len(panels) != len(decoder):
                raise ValueError(f"incomplete panel for {name}")
            for block, panel in zip(decoder, panels, strict=True):
                if any(row["rows"] != block[0]["rows"] or row["rank"] != rank for row in panel):
                    raise ValueError(f"unmatched panel geometry for {name}")
            families[name] = panels

        witnesses = []
        for sample, block in enumerate(decoder):
            rows = block[0]["rows"]
            if rows != 2292:
                continue
            delta = {}
            for base, current, prior in zip(decoder[0], block, reference[rows], strict=True):
                live = dict(current)
                if "history" not in prior:
                    live.pop("history", None)
                if live != prior:
                    raise ValueError("handoff probe changed the frozen decoder trace")
                if current["layer"] in (3, 4):
                    name = f'{current["layer"]}:{current["stage"]}'
                    delta[name] = len(compare_history(base, current, span=2164))
            if delta["3:attention-output"]:
                raise ValueError("corrected QSA output no longer agrees")
            detail = {}
            for name, panels in families.items():
                detail[name] = {a["stage"]: len(compare_history(a, b, span=2164))
                                for a, b in zip(panels[0], panels[sample], strict=True)}
                if len(detail[name]) != len(panels[0]):
                    raise ValueError(f"duplicate observed stages for {name}")
            first = next((name for name, count in delta.items() if count), None)
            witnesses.append(dict(sample=sample, rows=rows, first_decoder_difference=first,
                                  decoder_changed_blocks=delta, stage_changed_blocks=detail))
        if len(witnesses) < 2:
            raise ValueError("missing repeated matched handoff witness")
        result.append(dict(rank=rank, witnesses=witnesses))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen), indent=2))
