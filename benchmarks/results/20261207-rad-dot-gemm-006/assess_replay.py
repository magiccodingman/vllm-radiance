"""Keep per-rank replay results separate from frozen serving-control validation."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "20261207-rad-dot-hc-005"))
from assess_hc import main as assess_hc


def verify_rank(solo, mixed, rank):
    a, b = (r["batch_shape"][0] for r in (solo, mixed))
    if (a, b) != (1, 1418):
        raise ValueError("wrong native matrix geometry")
    for record in (solo, mixed):
        if (record["rank"], record["position"]) != (rank, 12298):
            raise ValueError("wrong owner coordinate")
    for key in ("normalized_sha256", "weight_sha256", "weight_dtype", "weight_shape",
                "weight_stride", "checkpoint", "linear_method"):
        if solo[key] != mixed[key]:
            raise ValueError(f"operand custody changed: {key}")
    return {
        "same_solo_replay_across_arms": solo["solo"]["sha256"] == mixed["solo"]["sha256"],
        "matched_replay_exact": [solo["native_match"], mixed["native_match"]],
        "different_native_shapes": solo["native"]["sha256"] != mixed["native"]["sha256"],
        "reproduced_delta": all((solo["native_match"], mixed["native_match"],
                                 solo["solo"]["sha256"] == mixed["solo"]["sha256"],
                                 solo["native"]["sha256"] != mixed["native"]["sha256"])),
        "arms": [solo, mixed],
    }


def main(run, baseline):
    serving = assess_hc(run, baseline)
    result = {"fidelity": serving["fidelity"], "ranks": {}}
    if not all(result["fidelity"].values()):
        return result
    for rank in range(2):
        obs = [json.loads((run / "target/captures" / f"{label}-replay-rank{rank}.json").read_text())
               for label in ("solo-trace", "mixed-trace")]
        result["ranks"][str(rank)] = verify_rank(*obs, rank)
    return result


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2))
