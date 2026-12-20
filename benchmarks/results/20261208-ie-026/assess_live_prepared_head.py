"""Grade live prepared-head coverage, transport and exact score agreement."""

import argparse
import json
from pathlib import Path
from statistics import median

from assess_first_decode_boundaries import read as read_json


def assess(roots, frozen):
    lifecycle = {}
    logits = {}
    for mode, run in roots.items():
        control = frozen[mode]
        report = read_json(run / "mode-results.json")
        if any(report[key] != control[key] for key in ("mode", "history_sha256", "committed")):
            raise ValueError(f"{mode} did not reproduce its authenticated forced history")
        stock = {row["position"]: row for row in control["rows"]}
        positions = [row["position"] for row in report["rows"]]
        if list(stock) != positions or len(positions) != control["committed"]:
            raise ValueError(f"{mode} did not cover every committed score")
        if any(any(row[key] != stock[row["position"]][key] for key in ("native_rows_for_request", "dtype"))
               for row in report["rows"]):
            raise ValueError(f"{mode} changed native row geometry or score dtype")
        logits[mode] = report["rows"]

        if (run / "exit-status.txt").read_text().strip() != "0":
            raise ValueError(f"{mode} did not complete normally")
        stream = read_json(run / "restored-stream.json")
        if not stream["done"] or stream["content_chunks"] < 1 or stream["finish_events"] != 1:
            raise ValueError(f"{mode} did not restore the experimental stream")
        receipt = {"run": run.name, "restored_stream": stream, "ranks": {}}
        first = positions[0]
        focal = positions[1]
        rank_geometry = None
        for rank in (0, 1):
            paths = (run / "observer/forced-mode").glob(f"prepared-head-*-rank-{rank}.json")
            waves = sorted((read_json(p) for p in paths), key=lambda row: row["positions"][0])
            if not waves:
                raise ValueError(f"{mode} did not execute the prepared head on rank {rank}")
            covering = [p for wave in waves for p in wave["positions"]]
            if covering != list(range(first, covering[-1] + 1)) or covering[:len(positions)] != positions:
                raise ValueError(f"{mode} rank {rank} did not cover an uninterrupted native history")
            geometry = [wave["positions"] for wave in waves]
            if rank_geometry is not None and geometry != rank_geometry:
                raise ValueError(f"{mode} TP ranks disagree on executed geometry")
            rank_geometry = geometry
            committed_waves = [wave for wave in waves if wave["positions"][0] <= positions[-1]]
            trailing_waves = waves[len(committed_waves):]
            if not committed_waves[0]["first_use"] or sum(wave["first_use"] for wave in committed_waves) != 1:
                raise ValueError(f"{mode} rank {rank} did not reuse one plan over the committed window")
            for wave in waves:
                if (wave["rank"] != rank or not 1 <= len(wave["positions"]) <= 4
                        or wave["resident_bytes"] > 768 * 1024**2
                        or wave["focal_reference_checked"] != (focal in wave["positions"])
                        or any(stock[p]["native_rows_for_request"] != len(wave["positions"])
                               for p in wave["positions"] if p in stock)):
                    raise ValueError(f"{mode} rank {rank} violated the sealed prepared-head contract")
            receipt["ranks"][rank] = dict(
                waves=committed_waves, all_uncommitted_waves=trailing_waves,
                cold_gpu_ms=committed_waves[0]["gpu_ms"],
                warm_gpu_ms_median=median(wave["gpu_ms"] for wave in committed_waves[1:]),
            )
        lifecycle[mode] = receipt

    left = logits["mtp0"]
    compared = {}
    for mode, right in logits.items():
        if mode == "mtp0":
            continue
        if [row["position"] for row in left] != [row["position"] for row in right]:
            raise ValueError("Prepared comparisons do not share the same logical positions")
        differences = [a["position"] for a, b in zip(left, right, strict=True) if a["sha256"] != b["sha256"]]
        compared[mode] = dict(exact=len(left) - len(differences), differing_positions=differences)
    stock_differences = {
        mode: [a["position"] for a, b in zip(logits[mode], frozen[mode]["rows"], strict=True)
               if a["sha256"] != b["sha256"]]
        for mode in roots
    }
    primary = "mtp" if "mtp" in compared else "dflash"
    return dict(history_sha256=frozen[primary]["history_sha256"], compared=len(left),
                **compared[primary], against_zero_draft=compared,
                different_from_native_stock=stock_differences, prepared=lifecycle, raw_logits=logits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zero_draft", type=Path)
    parser.add_argument("three_drafts", type=Path, nargs="?")
    parser.add_argument("--dflash", type=Path, help="Prepared-head DFlash2 run")
    parser.add_argument("--heldout-reference", type=Path, help="Use repeated in-session stock controls")
    args = parser.parse_args()
    arms = {"mtp0": args.zero_draft}
    if args.three_drafts is not None:
        arms["mtp"] = args.three_drafts
    if args.dflash is not None:
        arms["dflash"] = args.dflash
    if len(arms) < 2:
        parser.error("provide at least one speculative arm")
    root = Path(__file__).resolve().parent
    if args.heldout_reference:
        oracle = read_json(args.heldout_reference)
        frozen = {}
        for mode, run in arms.items():
            bracket = read_json(run / "observer/forced-mode/stock-bracket.json")
            before, after = bracket["before"], bracket["after"]
            if before != after or before["history_sha256"] != oracle["history_sha256"]:
                raise ValueError(f"{mode} changed its held-out stock history")
            frozen[mode] = before
        stock_control = oracle["raw_control"]
        if {k: v for k, v in frozen["mtp0"].items() if k != "mode"} != {
            k: v for k, v in stock_control.items() if k != "mode"
        }:
            raise ValueError("Zero-draft MTP did not reproduce the independently captured serial stock scores")
    else:
        frozen = {
            mode: read_json(root / f"a12-forced-stock-{'mtp0' if mode == 'mtp0' else 'mode'}-capture.json")
            ["arms"][mode]["capture"] for mode in arms
        }
    if len({report["history_sha256"] for report in frozen.values()}) != 1:
        raise ValueError("Frozen controls do not share a forced history")
    output = assess(arms, frozen)
    if args.heldout_reference:
        output["instrumented_completion_wall_ms"] = {
            mode: read_json(run / "observer/forced-mode/stock-bracket.json").get("completion_wall_ms")
            for mode, run in arms.items()
        }
        output["stock_brackets_repeated"] = True
        output["serial_stock_matches_independent_capture"] = True
        output["holdout_position"] = oracle["position"]
        serial = frozen["mtp0"]["rows"]
        output["stock_cross_mode_differences"] = {
            mode: [a["position"] for a, b in zip(serial, report["rows"], strict=True)
                   if a["position"] == b["position"] and a["sha256"] != b["sha256"]]
            for mode, report in frozen.items() if mode != "mtp0"
        }
    print(json.dumps(output, indent=2))
