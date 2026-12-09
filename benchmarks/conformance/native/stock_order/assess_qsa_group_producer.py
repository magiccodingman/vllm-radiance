"""Compare logical QSA key producer stages with matched verifier custody."""

import argparse
import json
from pathlib import Path

from assess_graph_norm_dispatch import read_rows
from assess_qsa_compressed_groups import assess as assess_groups
from qwen_r9700_lab.diagnostic_contract import require_sha
from qwen_r9700_lab.natural_telemetry import exact_native_id


def assess(run, control, *, verifier_position, group_position=10974, group_index=2725):
    summary = assess_groups(run, control, verifier_position=verifier_position, group_position=group_position)
    if not 0 <= group_index < (group_position + 1) // summary["compression_ratio"]:
        raise ValueError("producer group is outside the observed selector span")
    summary["group_index"] = group_index
    group_start = group_index * summary["compression_ratio"]
    arms = read_rows(run / "held-width3.json")
    fields = ("projection_input", "raw_k", "pooled_k", "normalized_k")
    for rank in (0, 1):
        captures = run / "captures"
        producer = read_rows(captures / f"qsa-group-producer-rank{rank}.jsonl")
        groups = read_rows(captures / f"qsa-compressed-groups-rank{rank}.jsonl")
        baseline = None
        for arm in arms:
            focal, = [item for item in arm["outputs"] if item["case"] == "timestamp"]
            request = "ie004-" + focal["owner"]
            observed = [
                row for row in producer
                if exact_native_id(row["owner"], request)
                and row.get("group_start", 10900) == group_start
                and row["stage"] != "query-projection"
            ]
            stages = {x["stage"]: x for x in observed}
            if len(observed) != len(stages) or set(stages) - {"projection", "compression"} or "projection" not in stages:
                raise ValueError("missing or duplicate key producer stages")
            projection = stages["projection"]
            compression = stages.get("compression")
            if (any(x["rank"] != rank or x["end"] - x["start"] != 3 for x in observed)
                    or (compression is not None and projection["start"] != compression["start"])):
                raise ValueError("key producer stage custody changed")
            values = list(projection["hashes"])
            if [len(value) for value in values] != [4, 4]:
                raise ValueError("unexpected projection fingerprint counts")
            if compression is not None:
                if [len(value) for value in compression["hashes"]] != [1, 1]:
                    raise ValueError("unexpected compression fingerprint counts")
                values += compression["hashes"]
                group, = [x for x in groups if exact_native_id(x["owner"], request)]
                if values[-1][0] != group["group_sha256"][group_index]:
                    raise ValueError("normalized producer differs from logical cache read")
            for value in values:
                for digest in value:
                    require_sha(digest)
            positions = compression["first_positions"] if compression else None
            if baseline is None:
                baseline = positions, values
            item, = [x for x in summary["arms"] if x["rank"] == rank and x["arm"] == arm["label"]]
            item["compression_observed"] = compression is not None
            if compression is not None:
                item["first_positions_exact"] = positions == baseline[0]
            item["producer_changed"] = {
                name: [i for i, (a, b) in enumerate(zip(original, actual, strict=True)) if a != b]
                for name, original, actual in zip(fields[:len(values)], baseline[1], values, strict=True)
            }
            if "k_reference" in projection:
                refs = projection["k_reference"]
                if set(refs) != {"packed", "one", "rounded_fp64", "sliced"}:
                    raise ValueError("unexpected K reference routes")
                for entry in refs.values():
                    require_sha(entry["sha256"])
                    count = entry["different_from_fp64"]
                    if type(count) is not int or not 0 <= count <= 128:
                        raise ValueError("invalid K difference count")
                if refs["sliced"]["sha256"] != values[1][-1]:
                    raise ValueError("sliced K reference differs from the serving operand")
                item["k_reference"] = refs
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--verifier-position", type=int, required=True)
    parser.add_argument("--group-position", type=int, default=10974)
    parser.add_argument("--group-index", type=int, default=2725)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2))
