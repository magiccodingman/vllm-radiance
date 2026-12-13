"""Compare the layer-five expert IDs and actual BF16 mixing weights."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from assess_attention_hc_up_intervention import read_lines
from assess_native_layer2_routes import matrix
from dense_layer2_moe_capture import ROWS
from native_layer4_routes import digest
from replay_layer4_native_routes import compare_rows


def assess(run, frozen, reference_hash, *, layer=5):
    for arm in ("solo", "grouped"):
        for repeat in range(3):
            path = Path(arm) / f"{repeat}.json"
            if (run / path).read_bytes() != (frozen / path).read_bytes():
                raise ValueError(f"route observer changed the frozen response at {path}")
    obs = run / "observations"
    if sha256((obs / f"layer{layer}-native-router-history.json").read_bytes()).hexdigest() != reference_hash:
        raise ValueError("native route reference identity changed")
    rank_payloads, comparisons = [], []
    for rank in (0, 1):
        for name in (f"mixed-boundary-rank-{rank}.jsonl", f"layer{layer}-moe-rank-{rank}.jsonl"):
            if read_lines(run, name) != read_lines(frozen, name):
                raise ValueError(f"route observer changed frozen trace {name}")
        frames = []
        for wave, rows in enumerate(ROWS):
            stem = f"native-layer{layer}-route-rank{rank}-wave{wave}"
            path = obs / f"{stem}.json"
            if path.is_symlink() or path.stat().st_mode & 0o077 or not 0 < path.stat().st_size <= 4096:
                raise ValueError("invalid native route receipt custody")
            row = json.loads(path.read_bytes())
            if ((row["rank"], row["wave"], row["rows"], row["peer_rows"], row["token_slots"],
                 row["router_history_sha256"]) != (rank, wave, rows, rows - 2164, 8, reference_hash)
                    or row["weight_on_input"] is not False):
                raise ValueError("native route does not bind frozen layer-five scores")
            frames.append(tuple(matrix(obs, stem, name, rows, row[name]) for name in ("ids", "weights")))
        if any(not np.array_equal(frames[a][k], frames[b][k])
               for a, b in ((0, 1), (0, 2), (4, 5)) for k in range(2)):
            raise ValueError("layer-five native decisions drifted within geometry")
        comparisons.append(compare_rows(frames[0], tuple(value[-2164:] for value in frames[4])))
        rank_payloads.append([(digest(ids), digest(weights)) for ids, weights in frames])
    if rank_payloads[0] != rank_payloads[1]:
        raise ValueError("replicated layer-five route decisions disagree across ranks")
    return {"run": run.name, "frozen": frozen.name, "reference_sha256": reference_hash,
            "exact_wires": 6, "stock_solo_vs_mixed": comparisons[0],
            "all_rank_frame_digests": rank_payloads}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("reference_hash")
    parser.add_argument("--layer", type=int, choices=(5, 6), default=5)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, args.reference_hash, layer=args.layer), indent=2))
