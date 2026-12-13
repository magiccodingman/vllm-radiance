"""Derive a bounded diagnostic substitution from authenticated consumed weights."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from assess_native_layer2_routes import matrix
from native_layer4_routes import digest


def plan(run, assessment, *, layer=5):
    witness_rows = {5: [470, 1157, 1610], 6: [2046]}[layer]
    if assessment["run"] != run.name or assessment["exact_wires"] != 6:
        raise ValueError("native routing assessment does not own the capture")
    obs = run / "observations"
    expected_sha = assessment["reference_sha256"]
    if sha256((obs / f"layer{layer}-native-router-history.json").read_bytes()).hexdigest() != expected_sha:
        raise ValueError("native routing history identity changed")
    plans = []
    for rank in (0, 1):
        frames = []
        for wave, rows in ((0, 2164), (4, 2292), (5, 2292)):
            stem = f"native-layer{layer}-route-rank{rank}-wave{wave}"
            file = obs / f"{stem}.json"
            if file.is_symlink() or file.stat().st_mode & 0o077 or not 0 < file.stat().st_size <= 4096:
                raise ValueError("native route receipt custody changed")
            receipt = json.loads(file.read_bytes())
            if ((receipt["rank"], receipt["wave"], receipt["rows"], receipt["router_history_sha256"])
                    != (rank, wave, rows, expected_sha) or receipt["weight_on_input"] is not False):
                raise ValueError("native route receipt geometry or semantics changed")
            record = tuple(matrix(obs, stem, name, rows, receipt[name]) for name in ("ids", "weights"))
            if [digest(value) for value in record] != assessment["all_rank_frame_digests"][rank][wave]:
                raise ValueError("native packed route differs from assessed evidence")
            frames.append(record)
        ((solo_ids, solo), (ids, weights), repeat) = frames
        if any(not np.array_equal(a, b) for a, b in zip((ids, weights), repeat, strict=True)):
            raise ValueError("native repeat mismatch")
        focal_ids, focal_weights = ids[128:], weights[128:]
        if not np.array_equal(solo_ids, focal_ids):
            raise ValueError("native expert IDs or slot order changed")
        changed = np.argwhere(solo != focal_weights)
        expected_rows = assessment["stock_solo_vs_mixed"]["changed_focal_rows"]["shared_expert_weights"]
        if sorted(set(changed[:, 0].tolist())) != expected_rows or expected_rows != witness_rows:
            raise ValueError("native changes exceed the authenticated witness")
        plans.append({
            "ids_sha256": digest(ids), "stock_weights_sha256": digest(weights),
            "solo_focal_weights_sha256": digest(solo),
            "updates": [[int(row), int(slot), int(focal_ids[row, slot]),
                         int(focal_weights[row, slot]), int(solo[row, slot])] for row, slot in changed],
        })
    if plans[0] != plans[1]:
        raise ValueError("native TP ranks disagree")
    return {"capture": run.name, "reference_sha256": expected_sha, "rows": 2292,
            "start": 128, **plans[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("assessment", type=Path)
    parser.add_argument("--layer", type=int, choices=(5, 6), default=5)
    args = parser.parse_args()
    print(json.dumps(plan(args.run, json.loads(args.assessment.read_bytes()), layer=args.layer), indent=2))
