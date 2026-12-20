"""Measure only the exact K device interval, retaining request and cutoff guards."""
import argparse
import json
import math
from pathlib import Path

from assess_qsa_cutoff_key_only import rows
from qwen_r9700_lab.natural_telemetry import exact_native_id
from seal_qsa_key_owner_panel import without_owner


def assess(run, control):
    waves = rows(run, "held-width3.json")
    reference = rows(control, "held-width3.json")
    expected_wire = {wave["label"]: without_owner(wave["outputs"]) for wave in reference}
    if {wave["label"] for wave in reference} != {"baseline", "swap", "later-peer"}:
        raise ValueError("cost control lacks the frozen three-wave panel")
    if ({(wave["repeat"], wave["label"]) for wave in waves}
            != {(rep, label) for rep in range(3) for label in expected_wire} or len(waves) != 9):
        raise ValueError("owned K timing repeats are incomplete")
    wired = [without_owner(wave["outputs"]) for wave in waves]
    if wired != [expected_wire[wave["label"]] for wave in waves]:
        raise ValueError("owned K timing changed the frozen wire")

    results = {}
    for rank in (0, 1):
        output = results[str(rank)] = []
        owned_path = f"captures/qsa-piecewise-owned-key-rank{rank}.jsonl"
        margin_path = f"captures/qsa-cutoff-margin-rank{rank}.jsonl"
        owned = rows(run, owned_path)
        margins = rows(run, margin_path)
        prior_owned = dict(zip(expected_wire, without_owner(rows(control, owned_path)), strict=True))
        prior_margins = dict(zip(expected_wire, without_owner(rows(control, margin_path)), strict=True))
        for wave, event, margin in zip(waves, owned, margins, strict=True):
            focal, = [row["owner"] for row in wave["outputs"] if row["case"] == "timestamp"]
            timing = {key: event[key] for key in ("projection_ms", "assembly_ms", "total_ms")}
            stable = {key: value for key, value in event.items() if key not in {"owner", *timing}}
            frozen_margin = {key: value for key, value in margin.items() if key != "owner"}
            if (event["owner"] != focal or not exact_native_id(margin["owner"], focal)
                    or stable != prior_owned[wave["label"]] or frozen_margin != prior_margins[wave["label"]]):
                raise ValueError("timed K lost its original operation or cutoff evidence")
            if not all(math.isfinite(value) and value > 0 for value in timing.values()) or not math.isclose(
                    timing["projection_ms"] + timing["assembly_ms"], timing["total_ms"], abs_tol=0.001):
                raise ValueError("timed K returned invalid device intervals")
            output.append(dict(repeat=wave["repeat"], arm=wave["label"], packed=event["packed"], **timing))
    return dict(frozen_wire_and_cutoff=True, warmup_repeat=0, ranks=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("run", "control"):
        parser.add_argument(field, type=Path)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2))
