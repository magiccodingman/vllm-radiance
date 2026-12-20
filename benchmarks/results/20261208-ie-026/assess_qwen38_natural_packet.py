"""Verify custody of the natural Qwen3.8 token-14 packet against archived ranks."""

import argparse
import json
from pathlib import Path

from assess_qwen38_native_verifier import load_steps

POSITION = 26
PACKET = [25, 26, 27, 28]


def grade(current, archived):
    if (current / "exit-status.txt").read_text().strip() != "0" or (current / "watchdog-stop").exists():
        raise ValueError("guarded run did not complete")
    restored = json.loads((current / "restored-stream.json").read_bytes())
    wire = json.loads((current / "mtp.json").read_bytes())
    if not wire["frozen_wire"] or not restored["done"] or restored["finish_events"] != 1:
        raise ValueError("missing frozen wire or endpoint restoration")
    ranks = []
    for rank in (0, 1):
        old, new = (load_steps(root, "mtp", rank) for root in (archived, current))
        index, = [i for i, step in enumerate(old)
                  if [row["position"] for row in step["rows"]] == PACKET]
        if len(new) <= index:
            raise ValueError(f"rank {rank}: current trace ended before archived packet")
        current_positions = [row["position"] for row in new[index]["rows"]]
        geometry_exact = current_positions == PACKET
        if geometry_exact:
            prior, focal = (step[index]["rows"][PACKET.index(POSITION)] for step in (old, new))
            matches = {
                "focal_input_exact": prior["token"] == focal["token"],
                "focal_hidden_exact": prior["hidden_sha256"] == focal["hidden_sha256"],
                "focal_logits_exact": prior["logits_sha256"] == focal["logits_sha256"],
                "focal_top_token_exact": prior["top_ids"][0] == focal["top_ids"][0],
            }
        else:
            matches = {}
        ranks.append({"rank": rank, "archived_packet_step": index,
                      "current_positions": current_positions, "geometry_exact": geometry_exact,
                      "packet_prefix_exact": old[:index] == new[:index], **matches})
    return {"current": current.name, "archived": archived.name, "ranks": ranks,
            "wire": wire, "restored_stream": restored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("archived", type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
