"""Validate both native TP state replay lanes against a sealed failure plan."""

import argparse
import json
import os
import stat
from pathlib import Path

from .diagnostic_contract import authenticate, private_json, seal, write_private
from .natural_telemetry import exact_native_id
from .native_slot_replay import compare_native_state_outputs

def load_private_tensor(path):
    import torch

    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_mode & 0o077 or not 0 < info.st_size <= 16 * 1024**2):
            raise RuntimeError("invalid private native replay tensor file")
        return torch.load(stream, map_location="cpu", weights_only=True)


def assess(root, plan_path):
    plan = private_json(plan_path)
    authenticate(plan)
    index = plan["request_index"]
    step = plan["histories"]["right"]["observed_native_step"]
    native_position = step["positions"][0]
    native_token = step["input_ids"][0]
    requests = {}
    fidelity = {}
    for lane, side in (("target", "left"), ("width-three", "right")):
        doc = private_json(root/lane/"fidelity.json")
        authenticate(doc)
        if not doc["passed"] or doc["side"] != side or doc["replay_plan_sha256"] != plan["sha256"]:
            raise RuntimeError("native replay failed serving fidelity")
        fidelity[lane] = doc["sha256"]
        requests[lane] = private_json(root/lane/"on.json")["outputs"][index]["request_id"]

    rows = []
    for family, token_axis, cap in (("conv", 0, 16 * 1024**2), ("recurrent", 1, 32 * 1024**2)):
        for rank in (0, 1):
            frame = load_private_tensor(root/"validated-raw"/f"{family}-replay-{rank}.pt")
            source = load_private_tensor(root/"validated-raw"/f"{family}-source-{rank}-{native_position}.pt")
            source_stale = load_private_tensor(root/"validated-raw"/f"{family}-source-{rank}-stale.pt")
            owner = frame["ownership"]
            if (not exact_native_id(owner["request"], requests["width-three"])
                    or not exact_native_id(source["request"], requests["target"])
                    or source_stale["request"] != source["request"]
                    or source["token"] != native_token
                    or owner["negative_position"] <= native_position
                    or owner["end"] - owner["start"] != len(step["positions"])
                    or not 0 < owner["byte_span"] <= cap
                    or not source_stale["position"] == owner["stale_position"] < native_position
                    or not owner["position"] == source["position"] == native_position
                    or not owner["rank"] == source["rank"] == source_stale["rank"] == rank):
                raise RuntimeError("native state does not bind to the natural request")
            result = compare_native_state_outputs(frame["observed"], frame["outputs"], token_axis=token_axis,
                                                  first=owner["start"], end=owner["end"])
            rows.append({"family": family, "rank": rank, "start_position": native_position,
                         "stale_position": source_stale["position"], "negative_position": owner["negative_position"],
                         "compact_byte_span": owner["byte_span"], "reference_state_exact": owner["reference_window_exact"],
                         "native_rows": frame["observed"].shape[token_axis], "owner_rows": owner["end"]-owner["start"],
                         **result})
    receipt = seal({"schema": "radiance/ie006-native-state-replay/v1", "layer": 8,
                    "fidelity": fidelity, "plan": plan["sha256"], "rows": rows,
                    "qualified": all(row["qualified"] for row in rows)})
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture_root", "replay_plan", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    receipt = assess(args.capture_root, args.replay_plan)
    write_private(args.output, receipt)
    print(json.dumps(receipt))
    return 0 if receipt["qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
