"""Verify guarded layer-five QKVZ execution and its downstream boundaries."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_grouped_wire import comparisons
from assess_layer3_qsa_family import groups
from assess_layer5_gdn_history import STAGES
from assess_layer5_staged_live import SCHEDULE


def wires(run, control, mode):
    report = []
    solo = json.loads((run / "solo/0.json").read_bytes())["focal"]
    for wave, (rows, _) in enumerate(SCHEDULE):
        relative = Path("solo" if wave < 3 else "grouped") / f"{wave % 3}.json"
        before, after = [json.loads((root / relative).read_bytes()) for root in (control, run)]
        bypass = rows == 2168
        if ((mode == "noop" or bypass) and before != after
                or before.get("peer") != after.get("peer")):
            raise ValueError(f"frozen serving control changed at wave {wave}")
        report.append({"wave": wave, "rows": rows, "peer_exact": before.get("peer") == after.get("peer"),
                       "focal_vs_control": comparisons([(before["focal"], after["focal"])])[0],
                       "focal_vs_solo": comparisons([(solo, after["focal"])])[0]})
    return report


def gdn_waves(root, rank, layer):
    events = read_lines(root, f"layer{layer}-mixed-gdn-rank-{rank}.jsonl")
    starts = [index for index, event in enumerate(events) if event["stage"] == "input"]
    if len(starts) != len(SCHEDULE) or starts[0] != 0:
        raise ValueError("incomplete live QKVZ GDN traces")
    panels = [events[start:stop] for start, stop in zip(starts, starts[1:] + [len(events)], strict=True)]
    for (rows, _), panel in zip(SCHEDULE, panels, strict=True):
        expected = tuple(stage for stage in STAGES if (rows, stage) != (2168, "post-conv"))
        if (tuple(row["stage"] for row in panel) != expected
                or any((row["rank"], row["rows"]) != (rank, rows) for row in panel)):
            raise ValueError("live QKVZ GDN tap order or ownership changed")
    return panels


def assess(run, control, proof, mode, *, layer=5):
    result = {"run": run.name, "control": control.name, "mode": mode, "layer": layer,
              "wires": wires(run, control, mode), "ranks": []}
    if layer in (6, 8, 9, 10, 12) and mode == "noop":
        for arm in ("solo", "grouped"):
            for repeat in range(3):
                leaf = Path(arm) / f"{repeat}.json"
                if (run / leaf).read_bytes() != (control / leaf).read_bytes():
                    raise ValueError(f"sealed layer-six no-op wire changed: {leaf}")
    for rank in (0, 1):
        if layer == 8:
            for leaf in (f"attention-family-layer8-rank-{rank}.jsonl",
                         f"layer7-moe-projection-intervention-rank-{rank}.jsonl"):
                if read_lines(run, leaf) != read_lines(control, leaf):
                    raise ValueError("QKVZ intervention changed the preceding numerical witness")
        if layer in (9, 10):
            upstream = layer - 1
            for stem in ("moe", "moe-projection-intervention", "mixed-gdn", "gdn-qkvz-intervention"):
                leaf = f"layer{upstream}-{stem}-rank-{rank}.jsonl"
                if read_lines(run, leaf) != read_lines(control, leaf):
                    raise ValueError(f"QKVZ intervention changed the layer-{upstream} handoff")
        if layer == 12:
            for stem in ("layer11-moe", "layer11-moe-projection-intervention", "qsa-family-layer11"):
                leaf = f"{stem}-rank-{rank}.jsonl"
                if read_lines(run, leaf) != read_lines(control, leaf):
                    raise ValueError("QKVZ intervention changed the layer-eleven handoff")
        raw_plan = (run / "observations" / f"layer{layer}-gdn-qkvz-plan-rank-{rank}.json").read_bytes()
        if sha256(raw_plan).hexdigest() != proof["sealed_plan_sha256_by_rank"][rank]:
            raise ValueError("live QKVZ plan differs from offline proof")
        plan = json.loads(raw_plan)
        if plan["rank"] != rank:
            raise ValueError("live QKVZ plan rank changed")
        canonical = plan["canonical_focal_sha256"]
        readbacks = read_lines(run, f"layer{layer}-gdn-qkvz-intervention-rank-{rank}.jsonl")
        expected = [entry for entry in SCHEDULE if entry[0] != 2168]
        for receipt, (rows, start) in zip(readbacks, expected, strict=True):
            if ((receipt["rank"], receipt["rows"], receipt["start"], receipt["mode"],
                 receipt["canonical_focal_sha256"]) != (rank, rows, start, mode, canonical)
                    or not 0 < receipt["planned_workspace_bytes"] <= 128 * 1024**2
                    or (mode == "candidate" and receipt["focal_after"] != canonical)):
                raise ValueError("invalid live QKVZ readback")
        name = f"mixed-boundary-rank-{rank}.jsonl"
        daemon, live = [groups(read_lines(root, name), 280) for root in (control, run)]
        old_gdn, new_gdn = [gdn_waves(root, rank, layer) for root in (control, run)]
        downstream = []
        for wave, (rows, _) in enumerate(SCHEDULE):
            strict_stock = mode == "noop" or rows == 2168
            stock = old_gdn[wave]
            current = new_gdn[wave]
            expected, observed = (stock, current) if strict_stock else (stock[:3], current[:3])
            if expected != observed:
                raise ValueError("QKVZ intervention changed frozen inputs or the stock projection")
            first = None
            for before, after in zip(daemon[wave], live[wave], strict=True):
                key = before["layer"], before["stage"]
                if key != (after["layer"], after["stage"]):
                    raise ValueError("decoder operation sequence changed")
                if before != after:
                    if strict_stock or key[0] < layer or key in ((layer, "entry"), (layer, "attention-input")):
                        raise ValueError(f"frozen decoder input changed at {key}")
                    if first is None:
                        first = key
            gdn_delta = {}
            if rows != 2168:
                gdn_delta = {a["stage"]: len(compare_history(a, b, span=2164))
                             for a, b in zip(new_gdn[0], current, strict=True)}
            decoder_delta = {a["stage"]: len(compare_history(a, b, span=2164))
                             for a, b in zip(live[0], live[wave], strict=True)
                             if a["layer"] == layer and "history" in a}
            detail = {"wave": wave, "rows": rows, "first_decoder_change_vs_control": first,
                      "compared_gdn_blocks_vs_solo": gdn_delta,
                      f"layer{layer}_decoder_blocks_vs_solo": decoder_delta}
            if layer in (6, 8, 9, 10, 12):
                detail["first_sampled_decoder_difference_vs_solo"] = next(
                    ([a["layer"], a["stage"]] for a, b in zip(live[0], live[wave], strict=True)
                     if a["row_sha256"] != b["row_sha256"]),
                    None,
                )
            downstream.append(detail)
        if len(daemon) != len(SCHEDULE) or len(live) != len(SCHEDULE):
            raise ValueError("decoder trace has unexpected wave coverage")
        result["ranks"].append({"rank": rank, "readbacks": readbacks, "downstream": downstream})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "control", "proof"):
        parser.add_argument(name, type=Path)
    parser.add_argument("mode", choices=("noop", "candidate"))
    parser.add_argument("--layer", type=int, choices=(5, 6, 8, 9, 10, 12), default=5)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.control, json.loads(args.proof.read_bytes()), args.mode,
                            layer=args.layer), indent=2))
