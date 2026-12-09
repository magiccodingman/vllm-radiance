"""Trace the downstream GDN mismatch in the exact-QSA reference fixture."""

import argparse
import json
from pathlib import Path

from assess_qsa_coupled import first_changed_token, span_differences
from assess_qsa_cutoff_key_only import rows
from assess_qsa_peer_placement import PLACEMENTS, verify_probe

FIRST = 10880
SPAN = 1424


def attest(run, prior=None):
    if prior is not None:
        verify_probe(run, prior)
        if span_differences(run) != span_differences(prior) or first_changed_token(run) != first_changed_token(prior):
            raise ValueError("downstream probe changed the frozen joint reference")
    results = {}
    for rank in (0, 1):
        waves = rows(run, "held-width3.json")
        captures = [
            rows(run, f"captures/{name}-rank{rank}.jsonl")
            for name in ("qsa-gdn16-span", "qsa-gdn16-state")
        ]
        if tuple(wave["label"] for wave in waves) != PLACEMENTS or any(len(trace) != 3 for trace in captures):
            raise ValueError("missing downstream placement evidence")
        traces = {}
        for wave in waves:
            owner, = [item["owner"] for item in wave["outputs"] if item["case"] == "timestamp"]
            span, state = [next(item for item in stream if item["owner"] == owner) for stream in captures]
            if any(span[k] != state[k] for k in ("size", "mode", "logical", "positions")):
                raise ValueError("downstream state and operand scope disagree")
            focal = span["logical"].index("timestamp")
            if span["positions"][focal] != FIRST+SPAN-1:
                raise ValueError("unexpected focal span positions")
            state_entries = {}
            for site, item in state["state"].items():
                start, end = item["starts"][focal:focal+2]
                if end-start != SPAN:
                    raise ValueError("state snapshot is outside the focal chunk")
                state_entries[site] = dict(initial=item["initial"][focal], sha256=item["hashes"]["timestamp"])
            traces[wave["label"]] = span["spans"], state_entries
        original, original_state = traces["baseline"]
        result = results[str(rank)] = {}
        for label in PLACEMENTS[1:]:
            compared, state = traces[label]
            if original.keys() != compared.keys() or original_state.keys() != state.keys():
                raise ValueError("downstream coverage differs across placements")
            changes = {}
            for site, item in original.items():
                other = compared[site]
                if len(item["rows"]) != SPAN or any(item[key] != other[key] for key in ("shape", "dtype")):
                    raise ValueError("downstream operand layout changed")
                changed = [FIRST+i for i, (a, b) in enumerate(zip(item["rows"], other["rows"], strict=True)) if a != b]
                changes[site] = dict(rows=len(changed), positions=changed)
            result[label] = dict(
                changed=changes,
                state={site: dict(initial=state[site]["initial"], exact=old == state[site])
                       for site, old in original_state.items()},
            )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("prior", type=Path)
    print(json.dumps(attest(**vars(parser.parse_args())), indent=2))
