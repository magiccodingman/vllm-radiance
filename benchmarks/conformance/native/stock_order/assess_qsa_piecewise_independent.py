"""Seal an independent prompt or compare its exact live K substitution."""
import argparse
import json
from pathlib import Path

from assess_cached_qsa_verifier import verifier_observations
from assess_qsa_cutoff_key_only import rows
from assess_qsa_piecewise_control import assess
from assess_qsa_piecewise_owned_cutoff import cutoff_panel
from qwen_r9700_lab.diagnostic_contract import require_sha
from qwen_r9700_lab.invariance_screen import assess_target_fidelity
from seal_qsa_projection_panel import checkpoint_weight


def seal(stock, prior):
    wire, frozen = [rows(root, "held-width3.json") for root in (stock, prior)]
    if len(wire) != 3 or len(frozen) != 3:
        raise ValueError("expected the three-wave held-out control")
    for wave, original in zip(wire, frozen, strict=True):
        if wave["label"] != original["label"]:
            raise ValueError("held-out wave order changed")
        for request, control in zip(wave["outputs"], original["outputs"], strict=True):
            changed_prompt = request["prompt_sha256"] != control["prompt_sha256"]
            if (request["case"] != control["case"] or request["cached"] != control["cached"]
                    or request["cached"] != 10880 or changed_prompt != (request["case"] == "timestamp")):
                raise ValueError("the held-out prompt does not isolate the changed uncached content")
    model = Path((stock / "target/model-path.txt").read_text().strip())
    weight = checkpoint_weight(model, 11)
    ranks = {}
    for rank in (0, 1):
        events = rows(stock, f"captures/qsa-piecewise-key-reference-rank{rank}.jsonl")
        if len(events) != 3:
            raise ValueError("held-out independent reference must cover all placements")
        shapes = ranks[str(rank)] = {}
        for wave in wire:
            focal, = [x["owner"] for x in wave["outputs"] if x["case"] == "timestamp"]
            event, = [row for row in events if row["owner"] == focal]
            expected = (2853, 0) if wave["label"] == "later-peer" else (2846, 1422)
            if (event["packed"], event["first_row"]) != expected or event["weight"] != weight:
                raise ValueError("held-out reference changed scheduler geometry or checkpoint weight")
            record = dict(first_row=event["first_row"],
                          rows={name: require_sha(value) for name, value in event["rows"].items()},
                          focal_k_reference=require_sha(event["focal_k_reference"]),
                          rational_words=event["rational_words"])
            if shapes.setdefault(str(event["packed"]), record) != record:
                raise ValueError("independent reference changed between equivalent scheduler layouts")
    return dict(layer=11, span=1424, weight=weight, ranks=ranks)


def compare(stock, candidate, seal_path, *, cutoff_position=11976):
    reference = json.loads(seal_path.read_text())
    wire = assess(candidate, stock)
    a, a_types = verifier_observations(stock, stock, selector_required=False)
    b, b_types = verifier_observations(candidate, candidate, selector_required=False)
    if a_types != b_types:
        raise ValueError("independent verifier descriptors differ")
    fidelity = assess_target_fidelity([(row.case, row.surface) for row in a], a, b)
    stock_cutoff, candidate_cutoff = (
        cutoff_panel(root, position=cutoff_position) for root in (stock, candidate)
    )
    ranks = {}
    trials = rows(candidate, "held-width3.json")
    for rank in (0, 1):
        events = rows(candidate, f"captures/qsa-piecewise-owned-key-rank{rank}.jsonl")
        if len(events) != len(trials):
            raise ValueError("independent K candidate must cover every frozen wave")
        results = ranks[str(rank)] = {}
        for wave in trials:
            focal, = [x["owner"] for x in wave["outputs"] if x["case"] == "timestamp"]
            event, = [row for row in events if row["owner"] == focal]
            expected = reference["ranks"][str(rank)][str(event["packed"])]
            if ((event["mode"], event["owned"], event["calls"]) != ("PIECEWISE", 1424, 1)
                    or not event["raw_query_stock"] or not event["peer_key_stock"]
                    or event["physical"] != expected["first_row"]
                    or event["reference_key_sha256"] != expected["focal_k_reference"]):
                raise ValueError("independent K substitution lost the declared certificate")
            label = wave["label"]
            x, y = stock_cutoff[str(rank)][label], candidate_cutoff[str(rank)][label]
            results[label] = dict(changed_key_rows=event["changed_key_rows"], exact={
                field: x["fingerprints"][field] == y["fingerprints"][field] for field in x["fingerprints"]
            }, stock_margin=x["margin"], canonical_margin=y["margin"])
    return dict(wire=wire, fidelity=fidelity, ranks=ranks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, args in (("seal", ("stock", "prior")), ("compare", ("stock", "candidate", "seal_path"))):
        child = modes.add_parser(mode)
        for arg in args:
            child.add_argument(arg, type=Path)
    args = vars(parser.parse_args())
    fn = {"seal": seal, "compare": compare}[args.pop("mode")]
    print(json.dumps(fn(**args), indent=2))
