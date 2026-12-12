"""Compare the expanded verifier against the frozen successor and rejected serial row."""

import argparse
import json
from pathlib import Path

from assess_qwen38_committed_packet_capture import bind_candidate
from assess_qwen38_committed_packet_joint import verify_manifest
from assess_qwen38_packet_rollover import bind, check, partition, read


def grade(root, reference, serial, manifest):
    verify_manifest(root, manifest)
    stream = json.loads((root / "restored-stream.json").read_bytes())
    check(
        (root / "exit-status.txt").read_text().strip() == "0"
        and not (root / "watchdog-stop").exists()
        and stream["done"]
        and stream["finish_events"] == 1
        and stream["content_chunks"] > 0,
        "restoration",
    )
    check(read(root / "mtp.json") == read(reference / "mtp.json"), "frozen serving wires")
    frozen = bind_candidate(reference)
    capture = root / "capture/mtp"
    results = []
    for rank in (0, 1):
        wire = f"rank{rank}.jsonl"
        check(read(capture / wire) == read(reference / "capture/mtp" / wire),
              "observer changed raw model outputs")
        (marked,) = partition(read(capture / wire))
        rows, _, transitions = bind(
            read(capture / f"rollover-rank{rank}.jsonl"), marked, rank, "mtp", (17, 22)
        )
        check(all(rows[p] == frozen[rank][0][p] for p in range(16, 22)),
              "observer changed a known committed position")
        check(all(t["matched_state"] for t in transitions), "verified packet custody")
        rejected = json.loads(
            (serial / "capture/control" / f"rejected-band-rank{rank}.json").read_bytes()
        )
        check(
            (rejected["rank"], rejected["position"], rejected["layer"], rejected["mismatch"])
            == (rank, 22, 1, ["a", "b"])
            and set(rejected["completed_layers"]) == {"0"},
            "wrong serial rejection",
        )
        prior = rejected["completed_layers"]["0"]
        expected = rows[22]["layers"][0]
        check(len(expected) == len(prior) and all(len(v) == 1 for v in prior),
              "incomplete layer-zero output")
        results.append(dict(
            rank=rank,
            position=22,
            layer_zero_outputs_exact=[v[0] == x for v, x in zip(prior, expected, strict=True)],
            verifier_packet=rows[22]["packet"],
            verifier_accepted=rows[22]["accepted"],
            verifier_offset=rows[22]["offset"],
        ))
    return dict(results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("root", "reference", "serial"):
        parser.add_argument(path, type=Path)
    parser.add_argument("manifest")
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
