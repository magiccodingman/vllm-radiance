"""Verify the matched layer-seven QSA witness without changing runtime dispatch."""

import argparse
import hashlib
import json
from pathlib import Path

from assess_attention_hc_up_intervention import compare_history, read_lines
from assess_layer3_qsa_family import groups
from dense_layer2_moe_capture import ROWS


FUSED = ("input", "raw-qkv", "effective-qkv", "attention-result", "projection-input", "projection-output")
DECOMPOSED = FUSED[:3] + ("query", "key", "value", "gate") + FUSED[3:]


def assess(run, frozen, *, noop=False, layer=7, packed=False):
    if layer not in (7, 11) or (packed and layer != 11):
        raise ValueError("unsupported QSA trace scope")
    for arm in ("solo", "grouped"):
        for repeat in range(3):
            path = Path(arm) / f"{repeat}.json"
            if (run / path).read_bytes() != (frozen / path).read_bytes():
                raise ValueError(f"QSA observer changed the frozen response {path}")
    ranks = []
    for rank in (0, 1):
        stems = (
            ("qsa-family-layer3", "layer6-mixed-gdn", "layer6-gdn-qkvz-intervention", "layer6-moe")
            if layer == 7 else
            ("layer10-moe", "layer10-moe-projection-intervention",
             "layer10-mixed-gdn", "layer10-gdn-qkvz-intervention")
        )
        for stem in stems:
            name = f"{stem}-rank-{rank}.jsonl"
            if read_lines(run, name) != read_lines(frozen, name):
                raise ValueError(f"QSA observer changed frozen trace {name}")
        name = f"mixed-boundary-rank-{rank}.jsonl"
        decoder_events = read_lines(run, name)
        comparable = [
            {key: value for key, value in row.items() if key != "history"}
            if layer == 11 and not packed and not noop and row["layer"] == layer else row for row in decoder_events
        ]
        if comparable != read_lines(frozen, name):
            raise ValueError("QSA observer changed the frozen decoder trace")
        outer = groups(decoder_events, 280)
        events = read_lines(run, f"qsa-family-layer{layer}-rank-{rank}.jsonl")
        retained = []
        if packed:
            if events != read_lines(frozen, f"qsa-family-layer{layer}-rank-{rank}.jsonl"):
                raise ValueError("packed operand capture changed the internal QSA trace")
            for rows in (2164, 2292):
                base = run / "observations" / f"layer{layer}-qkv-rank{rank}-m{rows}"
                manifest = json.loads(base.with_suffix(".json").read_bytes())
                if (manifest["rank"], manifest["rows"], manifest["focal_start"]) != (
                    rank, rows, rows - 2164
                ):
                    raise ValueError("packed capture ownership or placement changed")
                for name, shape in (("operand", [rows, 2048]), ("output", [64, 4608])):
                    payload = base.with_name(f"{base.name}-{name}.raw").read_bytes()
                    if (manifest[name]["shape"] != shape or len(payload) != 2 * shape[0] * shape[1]
                            or hashlib.sha256(payload).hexdigest() != manifest[name]["sha256"]):
                        raise ValueError("packed capture shape or digest changed")
                retained.append(manifest)
            if retained[0]["weight_sha256"] != retained[1]["weight_sha256"]:
                raise ValueError("packed weight changed between geometries")
        readbacks = []
        if noop:
            if events != read_lines(frozen, f"qsa-family-layer{layer}-rank-{rank}.jsonl"):
                raise ValueError("QKV no-op changed the frozen internal QSA trace")
            readbacks = read_lines(run, f"layer{layer}-qkv-noop-rank{rank}.jsonl")
            expected_rows = [rows for rows in ROWS if rows in (2164, 2292)]
            if [item["rows"] for item in readbacks] != expected_rows:
                raise ValueError("QKV no-op did not cover the matched geometries only")
            for item in readbacks:
                plan_path = run / "observations" / f"layer{layer}-qkv-plan-rank{rank}-m{item['rows']}.json"
                plan = json.loads(plan_path.read_bytes())
                if (item["rank"] != rank or item["start"] != item["rows"] - 2164
                        or item["canonical_sha256"] != plan["canonical_sha256"]
                        or item["before"] != item["after"]):
                    raise ValueError("QKV no-op placement or packed readback changed")
        panels = []
        for event in events:
            if event["stage"] == "input":
                panels.append([])
            if not panels:
                raise ValueError("QSA output preceded input")
            panels[-1].append(event)
        summary = []
        for wave, (panel, decoder, rows) in enumerate(zip(panels, outer, ROWS, strict=True)):
            stages = tuple(event["stage"] for event in panel)
            if (stages not in (FUSED, DECOMPOSED)
                    or any((event["layer"], event["rank"], event["rows"]) != (layer, rank, rows) for event in panel)):
                raise ValueError("QSA geometry, rank or stage order changed")
            for inner, outer_stage in ((panel[0], "attention-input"), (panel[-1], "attention-output")):
                boundary = next(x for x in decoder if (x["layer"], x["stage"]) == (layer, outer_stage))
                if inner["history"] != boundary["history"]:
                    raise ValueError("QSA internal trace differs from the authenticated external boundary")
            if panel[1]["history"] != panel[2]["history"]:
                raise ValueError("raw layer-seven QKV was unexpectedly modified")
            solo = {event["stage"]: event for event in panels[0]}
            changes = {event["stage"]: len(compare_history(solo[event["stage"]], event, span=2164))
                       for event in panel if event["stage"] in solo}
            if (layer == 7 or packed or noop) and wave in (4, 5) and changes["input"]:
                raise ValueError("matched QSA inputs diverged")
            summary.append({"wave": wave, "rows": rows,
                            "path": "fused" if stages == FUSED else "decomposed",
                            "changed_blocks": changes,
                            "first_difference": next((stage for stage, count in changes.items() if count), None)})
        if panels[0] != panels[1] or panels[0] != panels[2] or panels[4] != panels[5]:
            raise ValueError("within-geometry QSA trace changed")
        result = {"rank": rank, "waves": summary}
        if noop:
            result["readbacks"] = readbacks
        if packed:
            result["retained"] = retained
        ranks.append(result)
    return {"run": run.name, "frozen": frozen.name, "wires_exact": 6, "ranks": ranks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--noop", action="store_true")
    parser.add_argument("--layer", type=int, choices=(7, 11), default=7)
    parser.add_argument("--packed", action="store_true")
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.frozen, noop=args.noop, layer=args.layer, packed=args.packed), indent=2))
