"""Verify the full position-17 attention inventory and held-out serial layer seven."""

import argparse
import json
from pathlib import Path
import subprocess

from assess_qwen38_committed_attention import json_lines, require
from stage_qwen38_committed_attention import checksum, SOURCES


def grade(campaign, held_out, start=17, source=None):
    require(start == 17 or source is not None, "successor requires frozen predecessor")
    geometry = list(range(start, start + 4))
    held_out_layer = {17: 8, 21: 4}[start]
    root = campaign.with_name(f"{campaign.name}-mtp")
    frozen = source or campaign.parent / SOURCES["mtp"][0]
    manifest = root / "target/inputs.sha256"
    require(checksum(manifest) == (campaign / "mtp.manifest").read_text().strip(), "manifest")
    subprocess.run(["sha256sum", "--check", "--quiet", manifest], check=True)
    restore = json.loads((root / "restored-stream.json").read_bytes())
    require(
        (root / "exit-status.txt").read_text().strip() == "0"
        and not (root / "watchdog-stop").exists()
        and restore["done"] and restore["content_chunks"] > 0 and restore["finish_events"] == 1,
        "terminal worker or restoration gate",
    )
    wires = json_lines(root / "mtp.json")
    stock = json_lines(frozen / "mtp.json")
    require(
        [row["arm"] for row in wires] == ["before", "causal", "after"]
        and all(row["exact"] for row in wires)
        and (wires[0], wires[-1]) == (stock[0], stock[-1]),
        "stock wire controls",
    )
    results = []
    capture = root / "capture/mtp"
    for rank in (0, 1):
        rows = json_lines(capture / f"attention{start}-family-rank{rank}.jsonl")
        require(
            [row["layer"] for row in rows] == list(range(3, 64, 4)),
            "full-attention inventory",
        )
        changed = {}
        for row in rows:
            core = row["stages"]["core"]
            applied = core["causal"]
            require(
                (row["rank"], row["role"], row["packet"]) == (rank, "mtp", geometry)
                and tuple(row["stages"]) == ("qkv", "core", "output")
                and len(applied["applied_rows"]) == len(applied["stock_rows"]) == 4
                and core["paged"] == applied["applied_rows"][:1]
                and core["output"] == applied["stock_rows"][:1],
                "bounded paged application",
            )
            changed[row["layer"]] = sum(a != b for a, b in zip(
                applied["applied_rows"], applied["stock_rows"], strict=True
            ))
        rollover = f"rollover-rank{rank}.jsonl"
        packets = json_lines(capture / rollover)
        prior = json_lines(frozen / "capture/mtp" / rollover)
        focal_index = {17: 1, 21: 2}[start]
        require(
            packets[:focal_index] == prior[:focal_index]
            and packets[focal_index]["packet"] == geometry,
            "predecessor and focal geometry",
        )
        if start == 21:
            raw = f"capture/mtp/rank{rank}.jsonl"
            on, off = (json_lines(path / raw) for path in (root, frozen))
            require(on[:3] == off[:3] and on[3]["rows"][0]["position"] == 21,
                    "positions 17–20 raw wire changed")
            for witness in ("norm17-applied", "norm18-applied"):
                name = f"capture/mtp/{witness}-rank{rank}.json"
                require((root / name).read_bytes() == (frozen / name).read_bytes(),
                        "the committed norm receipt changed")
        target = json.loads(
            (held_out / f"capture/control/rejected-band-rank{rank}.json").read_bytes()
        )
        require((target["rank"], target["position"], target["layer"]) == (rank, start, held_out_layer),
                "held-out serial boundary")
        exact = {
            layer: all(a == [b[0]] for a, b in zip(expected, packets[focal_index]["layers"][layer], strict=True))
            for layer, expected in target["completed_layers"].items()
        }
        require(set(exact) == {str(i) for i in range(held_out_layer)}
                and all(exact[str(i)] for i in range(held_out_layer - 1)),
                "family intervention changed the established serial prefix")
        results.append(dict(rank=rank, changed_attention_rows=changed,
                            serial_decoder_exact=exact,
                            later_packets=[row["packet"] for row in packets[focal_index + 1:]]))
    return dict(results=results, candidate_wire_sha256=wires[1]["sha256"],
                candidate_wire_changed=wires[1]["sha256"] != stock[1]["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("held_out", type=Path)
    parser.add_argument("--start", type=int, choices=(17, 21), default=17)
    parser.add_argument("--source", type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
