import argparse
import json
from pathlib import Path

from qwen_r9700_lab.natural_telemetry import require_emitted_coverage, require_execution_mode_coverage

parser = argparse.ArgumentParser(description="Require exact runner mode and output parity for the TP2 pair.")
parser.add_argument("--eager", type=Path, default=Path("/eager"))
parser.add_argument("--graph", type=Path, default=Path("/graph"))
parser.add_argument("--prefill-mode", choices=("NONE", "PIECEWISE"), default="NONE")
parser.add_argument("--decode-mode", choices=("FULL", "PIECEWISE"), default="FULL")
parser.add_argument("--require-joint-prefill", action="store_true",
                    help="require both complete owned prompts in a single native prefill step")
args = parser.parse_args()
eager, graph = args.eager, args.graph
streams = ("gdn-natural-head-rank0", "gdn-natural-head-rank1", "gdn-natural-logits-rank0")
coverage = {}
agreements = {}
for order in ("focal-first", "focal-last"):
    coverage[order] = {}
    agreements[order] = {}
    for rank in (0, 1):
        path = graph / f"captures/shared-tp2-{order}-rank{rank}-execution.jsonl"
        expected = {**dict.fromkeys(range(128), args.prefill_mode),
                    **dict.fromkeys(range(128, 135), args.decode_mode)}
        records = [json.loads(line) for line in path.read_text().splitlines()]
        modes = require_execution_mode_coverage(records, ("focal", "peer"), expected)
        if args.require_joint_prefill:
            owners = {owner: list(range(128)) for owner in modes}
            if not any(row["mode"] == args.prefill_mode and row["positions"] == owners
                       for row in records):
                raise ValueError(f"no joint native prefill at {order=} {rank=}")
        coverage[order][rank] = {
            owner: {("eager_prefill_tokens" if args.prefill_mode == "NONE" else "piecewise_prefill_tokens"): 128,
                    ("full_decode_tokens" if args.decode_mode == "FULL" else "piecewise_decode_tokens"): 7}
            for owner in modes
        }
    replies = [json.loads((root / f"{order}-wire.json").read_text()) for root in (eager, graph)]
    for owner in ("focal", "peer"):
        left, right = (lane[owner] for lane in replies)
        changed = {}
        for stream in streams:
            arms = []
            for root, reply in ((eager, left), (graph, right)):
                path = root / "evidence" / f"{stream}.jsonl"
                rows = [row for row in map(json.loads, path.read_text().splitlines()) if row["owner"] == reply["owner"]]
                require_emitted_coverage(dict(usage=reply["usage"], tokens=reply["choice"]["token_ids"]), rows)
                if [row["position"] for row in rows] != list(range(127, 135)):
                    raise ValueError("raw comparison did not cover the exact generated positions")
                arms.append([{k:v for k,v in row.items() if k != "owner"} for row in rows])
            changed[stream] = [a["position"] for a,b in zip(*arms,strict=True) if a != b]
        agreements[order][owner] = dict(usage_exact=left["usage"]==right["usage"],
            wire={key:left["choice"][key]==right["choice"][key]
                  for key in ("token_ids","text","logprobs","finish_reason")},
            changed_raw_positions=changed)
print(json.dumps(dict(coverage=coverage, eager_vs_full=agreements),indent=2))
