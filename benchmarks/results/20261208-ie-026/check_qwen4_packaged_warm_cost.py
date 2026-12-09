"""Measure the installed TP2 prefill candidate with warm matched generation."""
import argparse
import json
from pathlib import Path
import statistics

from assess_qwen4_full_graph_telemetry import assess as assess_graph_telemetry
from assess_qwen4_packaged_natural import REQUEST, SITES
from check_qwen4_packaged_natural import TASKS, stream


PROMPT = TASKS["csharp-first-duplicate"][0]
ORDER = ("stock", "cert", "cert", "stock") * 3
START = 800
WARMUP = 4


def run(root):
    rows = []
    for tag, arm in enumerate(ORDER, START):
        rows.append(dict(tag=tag, arm=arm, warmup=tag < START + WARMUP,
                         **stream(PROMPT, arm, tag)))
    with (root / "warm-cost.json").open("x") as output:
        json.dump(rows, output, indent=2, allow_nan=False)


def assess(root, *, full_decode=False, tp_size=2):
    rows = json.loads((root / "warm-cost.json").read_text())
    if [(r["tag"], r["arm"], r["warmup"]) for r in rows] != [
        (tag, arm, tag < START + WARMUP) for tag, arm in enumerate(ORDER, START)
    ]:
        raise ValueError("Warmup and measured requests did not follow the paired plan")
    plan = {row["tag"]: row["arm"] for row in rows}
    dispatch = {}
    geometry = set()
    files = {path.name for path in (root / "capture").glob("rank*.jsonl")}
    if files != {f"rank{rank}.jsonl" for rank in range(tp_size)}:
        raise ValueError("Warm cost rank projection receipts do not match the TP profile")
    for rank in range(tp_size):
        seen = set()
        costs = []
        for line in (root / "capture" / f"rank{rank}.jsonl").read_text().splitlines():
            event = json.loads(line)
            mark = REQUEST.fullmatch(event["request"])
            if mark is None:
                raise ValueError("Unexpected installed dispatch request")
            arm, raw_tag = mark.groups()
            tag = int(raw_tag)
            site = event["site"]
            if (plan.get(tag) != arm or event["rank"] != rank or event["mode"] != arm
                    or event["graph_mode"] != "NONE" or site not in SITES or (tag, site) in seen):
                raise ValueError("Invalid installed request attribution")
            mode_is_tiled = event.get("tp_size") == 1
            if mode_is_tiled:
                widths = {"main_qkv": 4608, "gdn_qkvz": 6144}
                if tp_size != 1 or arm != "cert" or event.get("tile_widths") != [widths[site]] * 2:
                    raise ValueError("Invalid TP1 tile geometry in the warm cost receipt")
            if tp_size == 1 and arm == "cert" and not mode_is_tiled:
                raise ValueError("TP1 certified warm cost did not attest its tiles")
            geometry.add(event["rows"])
            seen.add((tag, site))
            if arm == "cert" and tag >= START + WARMUP:
                costs.append(dict(tag=tag, site=site, kernel_ms=event["certified_ms"],
                                  temporary_bytes=event["temporary_bytes"]))
        if seen != {(tag, site) for tag in plan for site in SITES}:
            raise ValueError("Installed projection receipts are incomplete")
        dispatch[rank] = costs
    if len(geometry) != 1 or not 1 <= next(iter(geometry)) <= 512:
        raise ValueError("Matched prompt geometry changed")
    stats = {}
    for arm in ("stock", "cert"):
        samples = [r for r in rows if r["arm"] == arm and not r["warmup"]]
        stats[arm] = {metric: statistics.median(r[metric] for r in samples)
                      for metric in ("ttft_ms", "output_tps", "wall_ms")}
    result = dict(run=root.name, image=(root / "target/image-id.txt").read_text().strip(),
                  prompt_tokens=next(iter(geometry)), output_tokens=48,
                  requests=rows, medians=stats, scoped_dispatch=dispatch)
    if full_decode:
        runtime = assess_graph_telemetry((root / "full-replay-window.log").read_text())
        counts = {(row["mode"], row["unpadded"], row["padded"], row["padding"]):
                  row["iterations"] for row in runtime}
        prompt_tokens = result["prompt_tokens"]
        expected = {
            ("NONE", prompt_tokens, prompt_tokens, 0): len(rows),
            ("FULL", 1, 1, 0): len(rows) * (result["output_tokens"] - 1),
        }
        if counts != expected:
            raise ValueError(f"Unexpected warm cost runtime iteration counts: {counts!r}")
        result["runtime"] = runtime
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--assess", action="store_true")
    parser.add_argument("--full-decode", action="store_true")
    parser.add_argument("--tp-size", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.assess:
        print(json.dumps(assess(args.root, full_decode=args.full_decode, tp_size=args.tp_size), indent=2,
                         allow_nan=False))
    elif args.full_decode:
        parser.error("--full-decode requires --assess")
    else:
        run(args.root)
