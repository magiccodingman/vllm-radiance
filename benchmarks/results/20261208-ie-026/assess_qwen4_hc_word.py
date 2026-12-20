"""Assess a guarded one-word causal substitution against frozen stock and eager."""
import argparse
import json
from pathlib import Path

from assess_qwen4_decode_boundary import load_boundaries, validate_fidelity
from assess_qwen4_prefill_logit_probe import compare, load_run

FOCAL = ("stock", 20)


def assess(eager, graph, noop, substitute):
    same_wire = validate_fidelity(graph, noop)
    noop_boundary = load_boundaries(noop, same_wire, focal_row=True,
                                    mlp_interval=True, hc_internal=True)
    new = load_run(substitute)
    new_boundary = load_boundaries(substitute, new[0], focal_row=True,
                                   mlp_interval=True, hc_internal=True)
    stock = load_run(graph)
    eager_run = load_run(eager)
    for rank in range(2):
        control, altered = noop_boundary[rank], new_boundary[rank]
        for receipt in (control, altered):
            if receipt["intervention_matched"] is not True or receipt["mode"] != "PIECEWISE":
                raise ValueError("frozen graph word did not match and arm on both ranks")
        if control["consumed"] != altered["consumed"]:
            raise ValueError("intervention consumed a different focal token")
        before_silu = [r for r in control["records"] if r["layer"] == 0][:8]
        altered_before_silu = [r for r in altered["records"] if r["layer"] == 0][:8]
        if before_silu[-1]["stage"] != "hc-down" or before_silu != altered_before_silu:
            raise ValueError("intervention altered an upstream or original projection receipt")
    for key in stock[0].keys() - {FOCAL}:
        if new[0][key] != stock[0][key] or any(
                metadata != new[1][id_][0] for id_, (metadata, _) in stock[1].items()
                if id_[0] == key):
            raise ValueError("a nonfocal control changed")
    return {
        "substitute_vs_original_piecewise": compare(new, stock, FOCAL, FOCAL),
        "substitute_vs_original_eager": compare(new, eager_run, FOCAL, FOCAL),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for mode in ("eager", "graph", "noop", "substitute"):
        parser.add_argument(mode, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.eager, args.graph, args.noop, args.substitute),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
