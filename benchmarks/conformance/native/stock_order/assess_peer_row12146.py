"""Locate the producer of the changed layer-8 convolution input."""

import argparse
from collections import Counter
import json
from pathlib import Path

from assess_gdn8_full_span import assess as assess_span
from assess_qsa_cutoff_key_only import rows
from assess_qsa_peer_placement import PLACEMENTS


def assess(run, prior):
    panel = assess_span(run, prior)
    result = {}
    for rank in (0, 1):
        stream = f"captures/qsa-gdn8-span-rank{rank}.jsonl"
        live, frozen = [rows(arm, stream) for arm in (run, prior)]
        if [entry["spans"] for entry in live] != [entry["spans"] for entry in frozen]:
            raise ValueError("producer probe changed the frozen GDN spans")
        waves = rows(run, "held-width3.json")
        if tuple(wave["label"] for wave in waves) != PLACEMENTS:
            raise ValueError("incomplete placement panel")
        captures = rows(run, f"captures/qsa-producer-12146-rank{rank}.jsonl")
        if len(captures) != len(waves):
            raise ValueError("producer capture coverage differs from the wire")
        traces = {}
        for wave in waves:
            focal, = [item for item in wave["outputs"] if item["case"] == "timestamp"]
            capture, = [item for item in captures if item["owner"] == focal["owner"]]
            if (capture["position"], capture["physical"], capture["mode"]) != (
                    12146, {2846: 2688, 2853: 1266}[capture["size"]], "PIECEWISE"):
                raise ValueError("observed row differs from the authenticated focal geometry")
            traces[wave["label"]] = capture["boundaries"]
        baseline = traces["baseline"]
        report = result[str(rank)] = {}
        for label in PLACEMENTS[1:]:
            old, new = baseline, traces[label]
            if old.keys() != new.keys():
                raise ValueError("producer tap did not cover identical surfaces")
            excluded = {"qsa-main-slots", "qsa-token-to-req", "qsa7-main-slots", "qsa7-token-to-req"}
            differing = [site for site in old if site not in excluded and old[site] != new[site]]
            old_selected, new_selected = [arm.get("qsa7-selected", {}).get("selected") for arm in (old, new)]
            membership = None
            if old_selected is not None and new_selected is not None:
                old_count, new_count = [Counter(i for i in vector if i >= 0)
                                        for vector in (old_selected, new_selected)]
                membership = dict(exact=old_count == new_count, order_exact=old_selected == new_selected,
                                  baseline_only=sorted((old_count-new_count).elements()),
                                  comparison_only=sorted((new_count-old_count).elements()))
            report[label] = dict(
                changed_layer_boundaries=[site for site in differing if site.startswith(("embedding", "layer"))],
                changed_layer7_qsa_boundaries=[site for site in differing if site.startswith("qsa7-")],
                measured_layer7_qsa_boundaries=[site for site in old if site.startswith("qsa7-") and site not in excluded],
                layer7_qsa_selection=membership,
                gdn8_conv_positions=panel[str(rank)][label]["spans"]["conv-input"]["differing_positions"],
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("prior", type=Path)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2))
