"""Check seeded natural QSA generation on matching authenticated histories."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from assess_cached_qsa_verifier import verifier_observations
from assess_qsa_coupled import by_wave, first_changed_token, span_differences
from assess_qsa_cutoff_key_only import rows
from assess_qsa_peer_placement import PLACEMENTS
from qwen_r9700_lab.invariance_screen import assess_target_fidelity
from qwen_r9700_lab.qsa_reference_bundle import LAYERS


def assess(run, greedy, seed):
    waves = rows(run, "held-width3.json")
    greedy_waves = rows(greedy, "held-width3.json")
    if tuple(wave["label"] for wave in waves) != PLACEMENTS:
        raise ValueError("sampled placement panel is incomplete")
    wire = {}
    sampling_changes = {}
    for sample, control in zip(waves, greedy_waves, strict=True):
        if sample["label"] != control["label"]:
            raise ValueError("sampled and greedy placement order differ")
        label = sample["label"]
        for item, prior in zip(sample["outputs"], control["outputs"], strict=True):
            case = item["case"]
            if (item["sampling"] != dict(temperature=0.7, top_p=0.9, seed=seed + int(case == "key"))
                    or any(item[k] != prior[k] for k in ("case", "prompt_sha256", "cached"))):
                raise ValueError("sampled request did not use the pinned history, cache anchor and seed")
            wire[label, case] = {k: item[k] for k in ("prompt_sha256", "token_sha256", "text_sha256", "finish")}
            sampling_changes[f"{label}:{case}"] = item["token_sha256"] != prior["token_sha256"]
    if not any(sampling_changes.values()):
        raise ValueError("sampled panel did not produce a non-greedy output")
    if span_differences(run) != span_differences(greedy):
        raise ValueError("sampled execution perturbed the prefill projection spans")
    for rank in (0, 1):
        for layer in LAYERS:
            a, b = [by_wave(arm, rank, "qsa-piecewise-owned-key", layer) for arm in (run, greedy)]
            for placement in PLACEMENTS:
                if {k: v for k, v in a[placement].items() if k != "owner"} != {
                    k: v for k, v in b[placement].items() if k != "owner"
                }:
                    raise ValueError("seeded experiment changed sealed projection custody")

    observations, descriptors = verifier_observations(run, run)
    fidelity = {}
    for case, comparisons in (("timestamp", ("swap", "later-peer")), ("key", ("swap",))):
        for label in comparisons:
            def focal(placement):
                prefix = placement + ":"
                return [replace(item, case=item.case.removeprefix(prefix))
                        for item in observations if item.case.startswith(prefix + case + ":")]

            reference = focal("baseline")
            other = focal(label)
            limits = [(item.case, item.surface) for item in reference]
            if any(descriptors.get(("baseline:" + item.case, item.surface)) !=
                   descriptors.get((label + ":" + item.case, item.surface))
                   for item in reference if (label + ":" + item.case, item.surface) in descriptors):
                raise ValueError("sampled verifier descriptor changed across placement")
            fidelity[f"{case}:{label}"] = dict(
                exact_wire=wire["baseline", case] == wire[label, case],
                verifier=assess_target_fidelity(limits, reference, other),
            )
    return dict(seed=seed, temperature=0.7, top_p=0.9, sampled_differs_from_greedy=sampling_changes,
                focal_first_token_difference=first_changed_token(run), fidelity=fidelity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("greedy", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.greedy, args.seed), indent=2))
