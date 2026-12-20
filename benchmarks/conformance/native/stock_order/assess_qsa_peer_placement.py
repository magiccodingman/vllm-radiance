"""Compare a fixed focal history under stock and canonical peer placements."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from assess_cached_qsa_verifier import verifier_observations
from assess_qsa_cutoff_key_only import rows
from assess_qsa_piecewise_holdout_span import capture_panel
from qwen_r9700_lab.invariance_screen import assess_target_fidelity

PLACEMENTS = ("baseline", "swap", "later-peer")


def verify_probe(run, prior):
    observations, descriptors = verifier_observations(run, prior)
    old_observations, old_descriptors = verifier_observations(prior, prior)
    if (observations, descriptors) != (old_observations, old_descriptors):
        raise ValueError("new boundary taps changed the frozen verifier")
    for rank in (0, 1):
        current, old = [capture_panel(arm, rank) for arm in (run, prior)]
        for label in PLACEMENTS:
            new_hidden, new_span = current[label]
            old_hidden, old_span = old[label]
            if (new_span["spans"] != old_span["spans"] or any(
                value != new_hidden["boundaries"].get(site)
                for site, value in old_hidden["boundaries"].items() if site != "qsa-main-slots"
            )):
                raise ValueError("new boundary taps changed the frozen propagation")


def assess(run, *, require_wire_exact=True):
    waves = rows(run, "held-width3.json")
    if tuple(wave["label"] for wave in waves) != PLACEMENTS:
        raise ValueError("missing placement panel")
    wire = [next(item for item in wave["outputs"] if item["case"] == "timestamp") for wave in waves]
    if any(item["prompt_sha256"] != wire[0]["prompt_sha256"] for item in wire):
        raise ValueError("focal prompt changed")
    wire_exact = {
        label: {k: v for k, v in item.items() if k != "owner"} ==
        {k: v for k, v in wire[0].items() if k != "owner"}
        for label, item in zip(PLACEMENTS[1:], wire[1:], strict=True)
    }
    if require_wire_exact and not all(wire_exact.values()):
        raise ValueError("focal greedy outcome changed")
    observations, descriptors = verifier_observations(run, run)
    grouped = {}
    for label in PLACEMENTS:
        grouped[label] = [
            replace(item, case=item.case.split(":", 1)[1])
            for item in observations if item.case.startswith(label + ":timestamp:")
        ]
    reference = grouped["baseline"]
    required = [(item.case, item.surface) for item in reference]
    fidelity = {}
    for label in PLACEMENTS[1:]:
        for case, surface in required:
            if descriptors.get((label + ":" + case, surface)) != descriptors[("baseline:" + case, surface)]:
                raise ValueError("focal verifier descriptor changed")
        fidelity[label] = assess_target_fidelity(required, reference, grouped[label])
        if fidelity[label]["missing"] or (require_wire_exact and fidelity[label]["unmatched_history"]):
            raise ValueError("focal verifier histories do not match")
    ranks = {}
    for rank in (0, 1):
        reports = {}
        for stream in ("hidden", "selector"):
            traces = rows(run, f"captures/qsa-long-{stream}-rank{rank}.jsonl")
            reports[stream] = [next(trace for trace in traces if trace["owner"] == item["owner"]) for item in wire]
        ref_hidden, ref_selector = [reports[key][0] for key in ("hidden", "selector")]
        peer = ranks[str(rank)] = {}
        for index, label in enumerate(PLACEMENTS[1:], 1):
            hidden, selector = [reports[key][index] for key in ("hidden", "selector")]
            if (hidden["size"], hidden["logical"], hidden["positions"]) != (
                selector["size"], selector["logical"], selector["positions"]
            ):
                raise ValueError("focal geometry differs between capture streams")
            base, current = [entry["selectors"]["timestamp"] for entry in (ref_selector, selector)]
            if any(current[key] != base[key] for key in ("position", "visible", "sequence_length", "backend")):
                raise ValueError("selector's logical focal geometry changed")
            if any(item["invalid_visible_pages"] for item in (base, current)):
                raise ValueError("visible selector key has an invalid page")
            old = ref_hidden["boundaries"]
            new = hidden["boundaries"]
            if old.keys() != new.keys():
                raise ValueError("unequal boundary coverage")
            stages = [site for site in old if site not in ("final-carry", "qsa-main-slots", "qsa-token-to-req")
                      and old[site]["timestamp"] != new[site]["timestamp"]]
            peer[label] = dict(packed=hidden["size"], baseline_packed=ref_hidden["size"],
                               focal_request_index=hidden["logical"].index("timestamp"),
                               baseline_request_index=ref_hidden["logical"].index("timestamp"),
                               differing_key_blocks=sum(x != y for x, y in zip(
                                   base["key_groups"], current["key_groups"], strict=True)),
                               differing_score_blocks=sum(x != y for x, y in zip(
                                   base["score_groups"], current["score_groups"], strict=True)),
                               changed_boundaries=stages,
                               first_measured_boundary=stages[0] if stages else None)
    return dict(fidelity=fidelity, ranks=ranks, wire_exact=wire_exact)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("canonical", type=Path)
    parser.add_argument("--prior-stock", type=Path)
    parser.add_argument("--prior-canonical", type=Path)
    args = parser.parse_args()
    for arm in ("stock", "canonical"):
        prior = getattr(args, "prior_" + arm)
        if prior is not None:
            verify_probe(getattr(args, arm), prior)
    print(json.dumps({arm: assess(getattr(args, arm)) for arm in ("stock", "canonical")}, indent=2))
