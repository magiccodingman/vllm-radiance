"""Validate the focal RMSNorm intervention and the downstream gate consumer."""

import argparse
import json
from pathlib import Path
import subprocess

from assess_qwen38_committed_attention import json_lines, require
from assess_qwen38_gate17 import load_lane
from assess_qwen38_norm17 import fingerprint, word_differences
from stage_qwen38_committed_attention import checksum


def grade(campaign, reference, operands, position=17, layer=14):
    focal = position - 17
    root = campaign.with_name(f"{campaign.name}-mtp")
    manifest = root / "target/inputs.sha256"
    require(checksum(manifest) == (campaign / "mtp.manifest").read_text().strip(), "manifest")
    subprocess.run(["sha256sum", "--check", "--quiet", manifest], check=True)
    stream = json.loads((root / "restored-stream.json").read_bytes())
    require(
        (root / "exit-status.txt").read_text().strip() == "0"
        and not (root / "watchdog-stop").exists()
        and stream["done"] and stream["content_chunks"] > 0 and stream["finish_events"] == 1,
        "worker result and restore",
    )
    wires, prior_wires = (json_lines(r / "mtp.json") for r in (root, reference))
    require(
        [row["arm"] for row in wires] == ["before", "causal", "after"]
        and all(row["exact"] for row in wires)
        and (wires[0], wires[-1]) == (prior_wires[0], prior_wires[-1]),
        "frozen unmarked wire controls",
    )
    report = []
    for rank in (0, 1):
        cap = root / "capture/mtp"
        applied = json.loads((cap / f"norm{position}-applied-rank{rank}.json").read_bytes())
        a = load_lane(campaign, "mtp", rank, position, layer)
        b = load_lane(operands, "control", rank, position, layer)
        old = load_lane(operands, "mtp", rank, position, layer)
        require(
            (applied["rank"], applied["packet"], applied["layer"])
            == (rank, [17, 18, 19, 20], layer)
            and applied["peers_exact"] and applied["residual_exact"]
            and applied["output"] == fingerprint(a["input"][focal]) == fingerprint(b["input"][0])
            and applied["stock"] == fingerprint(old["input"][focal]),
            "focal intervention custody",
        )
        peers = [i for i in range(4) if i != focal]
        require(
            not word_differences(a["input"][peers].flatten(), old["input"][peers].flatten())
            and not word_differences(a["weight"].flatten(), old["weight"].flatten()),
            "gate consumer peers or weight changed",
        )
        name = f"capture/mtp/rollover-rank{rank}.jsonl"
        current, prior = (json_lines(r / name) for r in (root, reference))
        require(
            current[0] == prior[0]
            and current[1]["packet"] == prior[1]["packet"] == [17, 18, 19, 20]
            and all(current[1]["layers"][str(i)] == prior[1]["layers"][str(i)]
                    for i in range(layer)),
            "upstream candidate parity",
        )
        if position > 17:
            previous = f"capture/mtp/norm17-applied-rank{rank}.json"
            require(
                (root / previous).read_bytes() == (reference / previous).read_bytes()
                and all(
                    [stream[0] for stream in current[1]["layers"][str(i)]]
                    == [stream[0] for stream in prior[1]["layers"][str(i)]]
                    for i in range(64)
                ), "position-17 correction or committed decoder changed",
            )
            name = f"capture/mtp/rank{rank}.jsonl"
            current_wire, prior_wire = (
                next(frame["rows"][0] for frame in json_lines(r / name)
                     if [row["position"] for row in frame["rows"]] == [17, 18, 19, 20])
                for r in (root, reference)
            )
            require(current_wire == prior_wire, "position-17 raw wire changed")
        report.append(dict(rank=rank, gate_focal_differing_columns=word_differences(
            a["output"][focal], b["output"][0]),
            decoder_boundary_changed=(
                [stream[focal] for stream in current[1]["layers"][str(layer)]]
                != [stream[focal] for stream in prior[1]["layers"][str(layer)]]
            ),
            later_packets=[row["packet"] for row in current[2:]]))
    return dict(results=report, candidate_wire_changed=wires[1]["sha256"] != prior_wires[1]["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("campaign", "reference", "operands"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--position", type=int, default=17)
    parser.add_argument("--layer", type=int, default=14)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
