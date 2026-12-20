"""Compare the captured selector inputs on the preserved long-prefill witness."""
import argparse
import json
from pathlib import Path

from assess_qsa_cutoff_key_only import rows
from assess_qsa_long_boundary_trace import assess as assess_boundaries


def compare(eager, piecewise, passive_eager, passive_piecewise, verifier_path, attention_path):
    boundaries = assess_boundaries(eager, piecewise, passive_eager, passive_piecewise,
                                    json.loads(verifier_path.read_text()))
    prior = json.loads(attention_path.read_text())
    if json.loads(json.dumps(boundaries))["ranks"] != prior["ranks"]:
        raise ValueError("selector observer changed the prior attention boundary result")
    return dict(frozen_attention=True, ranks=compare_selectors(eager, piecewise))


def compare_selectors(eager, piecewise):
    report = {}
    for rank in (0, 1):
        arms = []
        for run, mode in ((eager, "NONE"), (piecewise, "PIECEWISE")):
            wires = rows(run, "held-width3.json")
            trace = rows(run, f"captures/qsa-long-selector-rank{rank}.jsonl")
            if len(trace) != len(wires):
                raise ValueError("selector trace does not cover the frozen wave panel")
            selected = {}
            for wave in wires:
                owner, = [case["owner"] for case in wave["outputs"] if case["case"] == "timestamp"]
                event, = [record for record in trace if record["owner"] == owner]
                if event["mode"] != mode or set(event["selectors"]) != {"timestamp", "key"}:
                    raise ValueError("selector trace has unexpected owner or mode coverage")
                for case, row in event["selectors"].items():
                    key = f"{wave['label']}:{case}"
                    expected = event["positions"][event["logical"].index(case)]
                    for name in ("key_groups", "score_groups"):
                        if len(row[name]) != max(0, min(row["visible"], row["columns"])):
                            raise ValueError("selector trace does not authenticate its visible prefix")
                    selected[key] = dict(row, scheduled_position=expected)
            arms.append(selected)
        left, right = arms
        if left.keys() != right.keys():
            raise ValueError("selector traces cover different cases")
        cases = report[str(rank)] = {}
        for case in left:
            cells = [left[case], right[case]]
            summary = {}
            for name in ("key_groups", "score_groups"):
                paired = list(zip(*(cell[name] for cell in cells)))
                different = [index for index, (a, b) in enumerate(paired) if a != b]
                summary[name] = dict(compared=len(paired), differing=len(different),
                                     first_differing=different[0] if different else None)
            for cell in cells:
                cell.pop("key_groups")
                cell.pop("score_groups")
            cases[case] = dict(eager=cells[0], piecewise=cells[1], **summary)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("eager", "piecewise", "passive_eager", "passive_piecewise", "verifier_path", "attention_path"):
        parser.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
