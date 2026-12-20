"""Assess matched live consume-site routing records separately from model fidelity."""
import argparse
import json
from pathlib import Path

from native_layer4_routes import STOCK
from replay_layer4_native_routes import route_difference


def assess(run):
    by_rank = {}
    laws = set()
    for rank in (0,1):
        path = run/"observations"/f"layer4-native-routes-rank-{rank}.jsonl"
        if not 0 < path.stat().st_size <= 65536:
            raise ValueError("missing or oversized live route receipts")
        samples = [json.loads(line) for line in path.read_text().splitlines()]
        if ([r["rows"] for r in samples[:3]] != [2164]*3 or len(samples) not in (5,6)
                or sum(r["rows"]==2292 for r in samples) < 2):
            raise ValueError("incomplete solo or mixed native route")
        arms = {}
        for sample in samples:
            rows = sample["rows"]
            if (sample["rank"] != rank or sample["focal_start"] != rows - 2164
                    or sample["logits_sha256"] != STOCK[rows] or sample["id_dtype"] != "int16"
                    or sample["weight_dtype"] != "bfloat16" or type(sample["apply_router_weight_on_input"]) is not bool):
                raise ValueError("route descriptor or focal logits differ from captured evidence")
            laws.add(sample["apply_router_weight_on_input"])
            previous = arms.setdefault(rows,sample)
            if sample != previous:
                raise ValueError("native selected IDs or weights changed within a matched geometry")
        by_rank[rank] = arms
    if len(laws) != 1:
        raise ValueError("expert weight application stage changed")
    for rows in STOCK:
        if any(by_rank[0][rows][k] != by_rank[1][rows][k] for k in by_rank[0][rows] if k != "rank"):
            raise ValueError("TP ranks disagree on native selected route payload")
    return {"run":run.name, "rank_payloads_equal":True, "within_geometry_exact":True,
            "apply_router_weight_on_input":laws.pop(),
            "stock_solo_vs_mixed":route_difference(by_rank[0][2164],by_rank[0][2292])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    print(json.dumps(assess(parser.parse_args().run),indent=2))
