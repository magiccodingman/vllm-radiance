"""Certify Block 20 with the retained Block 19 replay as the control."""
import argparse
import json
from pathlib import Path

import torch

from assess_next_wire_gdn2_causal import assess_gdn18_output, certify_gdn_sections
from assess_qsa19_out_causal import assess as verify_prior_replay
from assess_verifier_emissions import read


def assess(solo, mixed, frozen_solo, frozen_mixed, checkpoint, prior, *, block=20):
    previous = verify_prior_replay(solo, mixed, frozen_solo, frozen_mixed, checkpoint)
    baseline = {}
    for rank in (0, 1):
        baseline[str(rank)] = {
            arm: read(panel / "panel-3/observer" / f"next-wire-gdn{block}-rank-{rank}.json")
            for arm, panel in (("solo", frozen_solo), ("mixed", frozen_mixed))
        }
    certified = certify_gdn_sections(
        solo / "panel-3", mixed / "panel-3", checkpoint, baseline, block=block,
    )
    if any(previous["arms"][arm]["output_sha256"] != prior["arms"][arm]["output_sha256"]
           for arm in ("solo", "mixed")):
        raise ValueError("Block 20 intervention changed the certified Block 19 output")
    output = {
        arm: [
            read(panel / "panel-3/observer" / f"next-wire-gdn{block}-rank-{rank}.json")
            for rank in (0, 1)
        ]
        for arm, panel in (("solo", solo), ("mixed", mixed))
    }
    return {"combined": previous, f"certified_gdn{block}": certified, f"native_gdn{block}": output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solo", "mixed", "frozen_solo", "frozen_mixed", "checkpoint", "prior"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--output-baseline", type=Path)
    parser.add_argument("--block", type=int, choices=(20, 22), default=20)
    args = vars(parser.parse_args())
    output_baseline = args.pop("output_baseline")
    args["prior"] = read(args["prior"])
    torch.set_num_threads(2)
    report = assess(**args)
    if output_baseline is not None:
        report = assess_gdn18_output(
            args["solo"] / "panel-3", args["mixed"] / "panel-3", args["checkpoint"],
            report, read(output_baseline), block=20,
        )
    print(json.dumps(report, indent=2))
