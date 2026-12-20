"""Compare the expanded verifier against the frozen successor and rejected serial row."""

import argparse
import json
from pathlib import Path

from assess_qwen38_committed_packet_capture import bind_candidate
from assess_qwen38_committed_packet_joint import verify_manifest
from assess_qwen38_packet_rollover import bind, check, partition, read


def grade(root, reference, serial, manifest, position=22):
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
    layer, mismatch = {22: (1, ["a", "b"]), 24: (40, ["current", "a", "b"])}[position]
    span = (17, position - 1 if position == 24 else position)
    frozen = bind_candidate(reference)
    capture = root / "capture/mtp"
    results = []
    for rank in (0, 1):
        wire = f"rank{rank}.jsonl"
        check(read(capture / wire) == read(reference / "capture/mtp" / wire),
              "observer changed raw model outputs")
        (marked,) = partition(read(capture / wire))
        rows, _, transitions = bind(
            read(capture / f"rollover-rank{rank}.jsonl"), marked, rank, "mtp", span
        )
        check(all(rows[p] == frozen[rank][0][p] for p in range(16, position)),
              "observer changed a known committed position")
        check(all(t["matched_state"] for t in transitions), "verified packet custody")
        rejected = json.loads(
            (serial / "capture/control" / f"rejected-band-rank{rank}.json").read_bytes()
        )
        check(
            (rejected["rank"], rejected["position"], rejected["layer"], rejected["mismatch"])
            == (rank, position, layer, mismatch)
            and set(rejected["completed_layers"]) == {str(i) for i in range(layer)},
            "wrong serial rejection",
        )
        exact = {}
        for i in range(layer):
            prior = rejected["completed_layers"][str(i)]
            expected = rows[position]["layers"][i]
            check(len(expected) == len(prior) and all(len(v) == 1 for v in prior),
                  "incomplete observed decoder output")
            exact[i] = [v[0] == x for v, x in zip(prior, expected, strict=True)]
        results.append(dict(
            rank=rank,
            position=position,
            layer_zero_outputs_exact=exact[0],
            first_unequal_layer=next((i for i, outputs in exact.items() if not all(outputs)), None),
            decoder_layers_observed=layer,
            verifier_packet=rows[position]["packet"],
            verifier_accepted=rows[position]["accepted"],
            verifier_offset=rows[position]["offset"],
        ))
    return dict(results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("root", "reference", "serial"):
        parser.add_argument(path, type=Path)
    parser.add_argument("manifest")
    parser.add_argument("--position", type=int, choices=(22,24), default=22)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
