"""Authenticate paired GDN seam observations and report the first changed substage."""

import argparse
import json
from pathlib import Path

from assess_qwen38_packet_rollover import check, checksum, read


def grade(campaign, control, verifier, position=24, layer=38, *, allow_partial_gdn=False):
    records = [[], []]
    packet = [21, 22, 23, 24]
    for role, reference, exit_status, geometry in (
        ("control", control, "1", [position]),
        ("mtp", verifier, "0", packet),
    ):
        root = campaign.with_name(f"{campaign.name}-{role}")
        manifest = root / "target/inputs.sha256"
        for line in manifest.read_text().splitlines():
            expected, path = line.split("  ", 1)
            check(checksum(Path(path)) == expected, "sealed observer changed")
        check(
            (root / "exit-status.txt").read_text().strip() == exit_status
            and not (root / "watchdog-stop").exists(),
            "unexpected exit",
        )
        stream = json.loads((root / "restored-stream.json").read_bytes())
        check(stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0,
              "endpoint restoration")
        check(read(root / f"{role}.json") == read(reference / f"{role}.json"), "wire drift")
        for rank in (0, 1):
            capture = Path(f"capture/{role}")
            for name in (f"rank{rank}.jsonl", f"rollover-rank{rank}.jsonl"):
                check(read(root / capture / name) == read(reference / capture / name),
                      "observer changed frozen outputs")
            if role == "control":
                name = capture / f"rejected-band-rank{rank}.json"
                lhs, rhs = (json.loads((d / name).read_bytes()) for d in (root, reference))
                check({k: v for k, v in lhs.items() if k != "request"}
                      == {k: v for k, v in rhs.items() if k != "request"}, "rejection drift")
            path = root / capture / f"gdn-seam-{position}-layer{layer}-rank{rank}.json"
            mode = path.stat()
            check(0 < mode.st_size <= 8192 and mode.st_mode & 0o077 == 0, "capture bounds")
            row = json.loads(path.read_bytes())
            check(
                (row["rank"], row["role"], row["packet"], row["position"], row["layer"], row["offset"])
                == (rank, role, geometry, position, layer, geometry.index(position)),
                "wrong witness",
            )
            records[rank].append(row)

    report = []
    stages = ("input", "qkvz", "ba", "convolution", "convolution_split", "core", "z", "norm", "output")
    for rank, (serial, grouped) in enumerate(records):
        complete = all(k in row["gdn"] for row in (serial, grouped) for k in ("core", "z", "norm", "output"))
        check(complete or allow_partial_gdn, "incomplete GDN output observation")
        gdn = {k: serial["gdn"][k] == grouped["gdn"][k] if all(k in row["gdn"] for row in (serial, grouped))
               else None for k in stages}
        sites = ("input_norm", "post_norm", "gate_up", "down")
        check(all(tuple(row["modules"]) == sites for row in (serial, grouped)), "module inventory")
        modules = {name: {key: serial["modules"][name][key] == grouped["modules"][name][key]
                          for key in ("args", "kwargs", "output")} for name in sites}
        report.append(dict(
            rank=rank, gdn_exact=gdn, decoder_exact=modules, gdn_output_stages_complete=complete,
            gdn_observed={row["role"]: list(row["gdn"]) for row in (serial, grouped)},
        ))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("campaign", "control", "verifier"):
        parser.add_argument(path, type=Path)
    parser.add_argument("--allow-partial-gdn", action="store_true",
                        help="Authenticate the decoder seam while reporting missing GDN taps")
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
