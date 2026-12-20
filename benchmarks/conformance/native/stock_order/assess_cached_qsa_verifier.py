"""Compare full-vocabulary digests for the matched natural QSA cutoff panel."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from assess_qsa_cutoff_key_only import assess, rows
from qwen_r9700_lab.diagnostic_contract import digest
from qwen_r9700_lab.invariance_screen import assess_target_fidelity
from qwen_r9700_lab.natural_telemetry import emitted_target_observations


def verifier_observations(root, passive, *, selector_required=True):
    waves = rows(root, "held-width3.json")
    passive_waves = rows(passive, "held-width3.json")
    outputs = {}
    for wave, prior in zip(waves, passive_waves, strict=True):
        if wave["label"] != prior["label"]:
            raise ValueError("observer changed wave order")
        for wire, original in zip(wave["outputs"], prior["outputs"], strict=True):
            if {k: v for k, v in wire.items() if k != "owner"} != {
                k: v for k, v in original.items() if k != "owner"
            }:
                raise ValueError("observer changed frozen wire outcome")
            owner = wire["owner"]
            if not re.fullmatch(r"ie023-[0-9a-f]{32}", owner) or owner in outputs:
                raise ValueError("invalid or repeated natural owner")
            outputs[owner] = wave["label"], wire

    for rank in (0, 1):
        name = f"captures/qsa-cutoff-margin-rank{rank}.jsonl"
        if (not selector_required and not (root / "target" / name).exists()
                and not (passive / "target" / name).exists()):
            continue
        active = [{k: v for k, v in row.items() if k != "owner"} for row in rows(root, name)]
        control = [{k: v for k, v in row.items() if k != "owner"} for row in rows(passive, name)]
        if active != control or len(active) != len(waves):
            raise ValueError("verifier observer changed frozen selector fingerprints")

    observations = []
    descriptors = {}
    for surface in ("logits-rank0", "head-rank0", "head-rank1"):
        by_owner = defaultdict(list)
        for item in rows(root, f"evidence/gdn-natural-{surface}.jsonl"):
            by_owner[item["owner"]].append(item)
        if by_owner.keys() != outputs.keys():
            raise ValueError("verifier owner panel differs from the wire")
        for owner, (label, wire) in outputs.items():
            payload = json.loads((root / "target/evidence" / f"wire-{owner}.json").read_text())
            prompt, tokens = payload["prompt"], payload["tokens"]
            if (digest(prompt) != wire["prompt_sha256"] or digest(tokens) != wire["token_sha256"]
                    or len(tokens) != wire["committed"]):
                raise ValueError("private verifier wire fails its public fingerprint")
            first = len(prompt) - 1
            selected = sorted(
                (row for row in by_owner[owner] if first <= row["position"] < first + len(tokens)),
                key=lambda row: row["position"],
            )
            if [row["emitted"] for row in selected] != tokens:
                raise ValueError(f"{surface} does not identify the exact committed token vector")
            case = f"{label}:{wire['case']}"
            selected_observations = emitted_target_observations(case, surface, prompt, payload, selected)
            observations.extend(selected_observations)
            for observation, row in zip(selected_observations, selected, strict=True):
                descriptors[observation.case, surface] = row["dtype"]
    return observations, descriptors


def compare(stock, candidate, passive_stock, passive_candidate):
    cutoff = assess(stock, candidate, full_span=True, natural=True)
    passive_cutoff = assess(passive_stock, passive_candidate, full_span=True, natural=True)
    if cutoff != passive_cutoff:
        raise ValueError("verifier observer changed the frozen cutoff comparison")
    original, original_descriptors = verifier_observations(stock, passive_stock)
    altered, altered_descriptors = verifier_observations(candidate, passive_candidate)
    if original_descriptors != altered_descriptors:
        raise ValueError("verifier dtype panel changed")
    return dict(capture_preserved_cutoff=True,
                fidelity=assess_target_fidelity([(row.case, row.surface) for row in original],
                                               original, altered))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "candidate", "passive_stock", "passive_candidate"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(**vars(args)), indent=2))
