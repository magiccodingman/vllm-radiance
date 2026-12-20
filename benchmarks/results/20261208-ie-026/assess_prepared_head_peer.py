"""Distinguish live two-owner head isolation from serial request interleaving."""

import argparse
import json
from pathlib import Path

from assess_first_decode_boundaries import read


def assess(run, solo, reference):
    if (run / "exit-status.txt").read_text().strip() != "0":
        raise ValueError("The paired trial did not close its endpoint lease normally")
    stream = read(run / "restored-stream.json")
    if not stream["done"] or stream["content_chunks"] < 1 or stream["finish_events"] != 1:
        raise ValueError("Paired streaming restoration did not pass")
    root = run / "observer/forced-mode"
    official = read(run / "mode-results.json")
    bracket = read(root / "peer-bracket.json")
    if bracket["before"] != bracket["after"] or len(bracket["before"]) != 2:
        raise ValueError("Both owners must repeat their exact stock score records")
    focal, = [owner for owner, arm in bracket["prepared"].items() if arm == official]
    peer, = set(bracket["prepared"]) - {focal}
    if bracket["before"][peer] != bracket["prepared"][peer]:
        raise ValueError("Prepared projection changed the peer's live scores")

    stock = bracket["before"][focal]
    if (stock != reference["stock_focal"] or bracket["before"][peer] != reference["stock_peer"]
            or reference["rank_assembly_matches_raw_logits"] is not True):
        raise ValueError("Live stock arms did not reproduce the independently certified controls")
    if official["history_sha256"] != stock["history_sha256"] or official["committed"] != stock["committed"]:
        raise ValueError("Prepared focal history changed")
    positions = [r["position"] for r in official["rows"]]
    if len(positions) != 16:
        raise ValueError("Incomplete prepared focal history")
    for a, b in zip(official["rows"], stock["rows"], strict=True):
        fields = ("position", "native_rows_for_request", "native_batch_rows", "native_row_index", "dtype")
        if any(a.get(key) != b.get(key) for key in fields):
            raise ValueError("Prepared focal sampler row geometry changed")

    mixed = {}
    for rank in (0, 1):
        records = [read(p) for p in root.glob(f"prepared-head-*-rank-{rank}.json")]
        covering = sorted(pos for wave in records for pos in wave["positions"] if pos in positions)
        if covering != positions or sum(wave["focal_reference_checked"] for wave in records) != 1:
            raise ValueError(f"Rank {rank} did not cover the sealed focal reference and committed window")
        if sum(wave["first_use"] for wave in records) != 1:
            raise ValueError(f"Rank {rank} did not reuse a single immutable plan")
        locations = []
        for wave in records:
            count = len(wave["positions"])
            if wave["rank"] != rank or not 1 <= count <= 4:
                raise ValueError("Prepared rank or logical width changed")
            if wave["native_rows"] > count:
                if (wave["peer_unchanged"] is not True or not 1 <= wave["native_rows"] - count <= 4
                        or not 0 <= wave["focal_start"] <= wave["native_rows"] - count):
                    raise ValueError("Prepared projection lost the stock peer's local rows")
                locations.append(dict(positions=wave["positions"], native_rows=wave["native_rows"],
                                      focal_start=wave["focal_start"]))
        mixed[rank] = sorted(locations, key=lambda rec: rec["positions"][0])
    if not mixed[0] or mixed[0] != mixed[1]:
        raise ValueError("No matching overlapping native peer waves were observed on both ranks")

    isolated = solo["raw_logits"]["dflash"]
    if [r["position"] for r in isolated] != positions or solo["history_sha256"] != official["history_sha256"]:
        raise ValueError("Standalone control does not match the paired focal history")
    different = [
        a["position"] for a, b in zip(official["rows"], isolated, strict=True)
        if a["sha256"] != b["sha256"]
    ]
    return dict(run=run.name, restored_stream=stream, focal_positions=len(positions),
                peer_positions=bracket["prepared"][peer]["committed"], mixed=mixed,
                peer_full_raw_logits_exact=True, stock_before_after_exact=True, frozen_stock_exact=True,
                focal_differences_from_standalone=different)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("standalone_receipt", type=Path)
    parser.add_argument("mixed_reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, read(args.standalone_receipt), read(args.mixed_reference)), indent=2))
