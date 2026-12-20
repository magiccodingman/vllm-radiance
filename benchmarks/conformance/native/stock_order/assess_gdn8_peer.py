"""Assess bounded layer-8 GDN peer traces against the frozen QSA panel."""

import argparse
import json
from pathlib import Path

from assess_qsa_cutoff_key_only import rows
from assess_qsa_peer_placement import PLACEMENTS, verify_probe

FOCAL = "timestamp"
BOUNDARIES = (
    "projected-qkvz", "projected-ba", "post-convolution",
    "prepared-q", "prepared-k", "prepared-v", "prepared-g", "prepared-beta",
    "recurrent-output", "core-before-norm", "gate-z", "gated-norm",
)


def assess(run, prior):
    verify_probe(run, prior)
    results = {}
    for rank in (0, 1):
        tails = rows(run, f"captures/qsa-long-hidden-rank{rank}.jsonl")
        states = rows(run, f"captures/qsa-gdn8-state-rank{rank}.jsonl")
        waves = rows(run, "held-width3.json")
        if tuple(wave["label"] for wave in waves) != PLACEMENTS:
            raise ValueError("incomplete GDN placement panel")
        captures = {}
        for wave in waves:
            focal, = [item for item in wave["outputs"] if item["case"] == FOCAL]
            tail, = [row for row in tails if row["owner"] == focal["owner"]]
            state, = [row for row in states if row["owner"] == focal["owner"]]
            if any(tail[key] != state[key] for key in ("size", "logical", "mode", "positions")):
                raise ValueError("state slots are not attached to the focal scheduler witness")
            logical = tail["logical"].index(FOCAL)
            evidence = {}
            for site, item in state["state"].items():
                start, end = item["starts"][logical:logical + 2]
                evidence[site] = dict(chunk_tokens=end-start, initial=item["initial"][logical],
                                      sha256=item["hashes"][FOCAL])
            values = {stage: tail["boundaries"]["gdn8-" + stage][FOCAL]["sha256"]
                      for stage in BOUNDARIES if "gdn8-" + stage in tail["boundaries"]}
            values["attention-input"] = tail["boundaries"]["layer8-attention-input"][FOCAL]["sha256"]
            values["attention-output"] = tail["boundaries"]["layer8-attention-output"][FOCAL]["sha256"]
            captures[wave["label"]] = evidence, values
        pairs = results[str(rank)] = {}
        base_state, base_values = captures["baseline"]
        for label in PLACEMENTS[1:]:
            state, values = captures[label]
            if base_values.keys() != values.keys() or base_state.keys() != state.keys():
                raise ValueError("GDN trace coverage changes with placement")
            pairs[label] = dict(
                state={site: dict(initial_pair=[base_state[site]["initial"], item["initial"]],
                                  chunk_tokens=[base_state[site]["chunk_tokens"], item["chunk_tokens"]],
                                  hash_exact=base_state[site]["sha256"] == item["sha256"])
                       for site, item in state.items()},
                boundaries={site: "exact" if values[site] == base_values[site] else "differs"
                            for site in ("attention-input", *BOUNDARIES, "attention-output") if site in values},
                unobserved=[site for site in BOUNDARIES if site not in values],
            )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("prior", type=Path)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2))
