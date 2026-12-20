"""Grade a focal row substitution against the frozen serial and verifier lanes."""

import argparse
import json
from pathlib import Path
import subprocess

from assess_qwen38_committed_attention import json_lines, require
from stage_qwen38_committed_attention import checksum, SOURCES


def grade(campaign):
    roots = [campaign.with_name(f"{campaign.name}-{i}") for i in (1, 2)]
    captures = [root / "capture/mtp" for root in roots]
    frozen_root = campaign.parent / SOURCES["mtp"][0]
    frozen = frozen_root / "capture/mtp"
    serial = campaign.parent / SOURCES["control"][0] / "capture/control"
    shadow = campaign.parent / "ie026-q38-cache17-Q7rYWgpj-mtp" / "capture/mtp"
    frozen_wires = json_lines(frozen_root / "mtp.json")
    repeats = []
    for i, root in enumerate(roots, start=1):
        manifest = root / "target/inputs.sha256"
        require(checksum(manifest) == (campaign / f"{i}.manifest").read_text().strip(), "manifest")
        subprocess.run(["sha256sum", "--check", "--quiet", manifest], check=True)
        restore = json.loads((root / "restored-stream.json").read_bytes())
        require(
            (root / "exit-status.txt").read_text().strip() == "0"
            and not (root / "watchdog-stop").exists()
            and restore["done"] and restore["content_chunks"] > 0 and restore["finish_events"] == 1,
            "terminal worker or restoration gate",
        )
        wires = json_lines(root / "mtp.json")
        require(
            [row["arm"] for row in wires] == ["before", "causal", "after"]
            and all(row["exact"] for row in wires)
            and (wires[0], wires[-1]) == (frozen_wires[0], frozen_wires[-1]),
            "frozen wire controls",
        )
        repeats.append(wires[1])
    require(repeats[0] == repeats[1], "candidate wire repeatability")
    results = []
    for rank in (0, 1):
        name = f"attention17-rank{rank}.jsonl"
        stock_attention, = json_lines(shadow / name)
        rows = [json_lines(capture / name) for capture in captures]
        require(len(rows[0]) == 1 and rows[0] == rows[1], "causal receipt repeatability")
        applied = rows[0][0]["stages"]["core"].copy()
        causal = applied.pop("causal")
        require(
            applied == stock_attention["stages"]["core"]
            and causal == {"applied": applied["paged"], "peer_rows_exact": True},
            "substitution was not scoped to the authenticated focal row",
        )

        name = f"rollover-rank{rank}.jsonl"
        reference = json_lines(frozen / name)
        runs = [json_lines(capture / name) for capture in captures]
        require(
            all(len(run) >= 2 for run in runs)
            and runs[0][0] == runs[1][0] == reference[0]
            and runs[0][1]["packet"] == runs[1][1]["packet"] == [17, 18, 19, 20],
            "prior packet or first candidate packet changed",
        )
        target = json.loads((serial / f"rejected-band-rank{rank}.json").read_bytes())
        exact = {}
        for layer, expected in target["completed_layers"].items():
            a, b = (tuple(stream[0] for stream in run[1]["layers"][layer]) for run in runs)
            exact[layer] = a == b == tuple(stream[0] for stream in expected)
        require(set(exact) == {"0", "1", "2", "3"} and all(exact[str(l)] for l in range(3)),
                "causal run lacks the matched decoder prefix")
        results.append(dict(rank=rank, serial_decoder_exact=exact,
                            later_packets=[row["packet"] for row in runs[0][2:]]))
    return dict(results=results, candidate_wire_changed=repeats[0]["sha256"] != frozen_wires[1]["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    print(json.dumps(grade(parser.parse_args().campaign), indent=2))
