"""Compare focal projection operands only after proving observer wire fidelity."""

import argparse
import json
from pathlib import Path
import re

from qwen_r9700_lab.natural_telemetry import exact_native_id

MODES = ("stock", "check", "cert")
SITES = ("main_qkv", "gdn_qkvz")


def read_json(root, name):
    return json.loads((root / f"{name}.json").read_text())


def read_receipts(root, rank):
    path = root / "capture" / f"rank{rank}.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if any(row["rank"] != rank for row in records):
        raise ValueError(f"foreign rank in rank {rank} projection log")
    return records


def resolve(records, site, owner, rows, focal_rows, offset):
    matches = [row for row in records
               if row["site"] == site and exact_native_id(row["request"], owner)]
    if len(matches) != 1:
        raise ValueError(f"expected one {site} receipt for {owner}")
    row, = matches
    if (row["graph_mode"], row["rows"], row["focal_rows"], row["focal_start"]) != (
        "NONE", rows, focal_rows, offset
    ):
        raise ValueError(f"geometry changed for {site} {owner}")
    for field in ("focal_input_sha256", "focal_output_sha256"):
        if not re.fullmatch(r"[a-f0-9]{64}", row.get(field, "")):
            raise ValueError(f"invalid {field} for {site} {owner}")
    return row


def assess(control, observed):
    groups = read_json(observed, "grouped-serving")
    control_groups = read_json(control, "grouped-serving")
    if (len(groups) != 6 or len(control_groups) != 6 or
            read_json(observed, "solo-serving") != read_json(control, "solo-serving")):
        raise ValueError("incomplete or unmatched solo wires")
    wire_fields = ("mode", "focal_first", "focal", "peer")
    if any(any(a[key] != b[key] for key in wire_fields)
           for a, b in zip(groups, control_groups, strict=True)):
        raise ValueError("observer changed a focal or peer wire")
    result = []
    for rank in (0, 1):
        records = read_receipts(observed, rank)
        for i, group in enumerate(groups, 1):
            mode = MODES[(i - 1) % len(MODES)]
            first = i <= len(MODES)
            if group["mode"] != mode or group["focal_first"] != first:
                raise ValueError("unexpected mode or offset ordering")
            for site in SITES:
                solo = resolve(records, site, f"ie026-mhm-{mode}-100", 128, 128, 0)
                paired = resolve(records, site, f"ie026-mhm-{mode}-{i}", 256, 128, 0 if first else 128)
                if any(row["mode"] != mode or row.get("exact_crosscheck", False) != (mode == "check")
                       for row in (solo, paired)):
                    raise ValueError(f"projection mode changed for {site} {mode}")
                result.append(dict(
                    rank=rank, site=site, mode=mode, offset=paired["focal_start"],
                    input_exact=solo["focal_input_sha256"] == paired["focal_input_sha256"],
                    output_exact=solo["focal_output_sha256"] == paired["focal_output_sha256"],
                ))
    return dict(control=control.name, observed=observed.name, wires_exact=True, operands=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("observed", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.control, args.observed), indent=2))
