"""Grade the two FULL-graph verifier arms under identical sealed histories."""
import argparse
import json
from pathlib import Path

from assess_graph_norm_dispatch import read_rows
from assess_short_forced_panel import compare, focal_frame, observations


def graph_custody(root, *, owned_cases=None):
    rows = read_rows(root / "captures" / "ie023-natural-rank0.jsonl")
    peer = read_rows(root / "captures" / "ie023-natural-rank1.jsonl")
    if rows != peer:
        raise ValueError("graph ownership differs between ranks")
    receipt = json.loads((root / "held-width3.json").read_text())
    roles = {"ie004-" + item["owner"]: item["case"] for item in receipt}
    selected = [
        dict(batch=row["batch"], graph_mode=row["graph_mode"],
             rows=[(roles[owner], index, pos)
                   for owner, index, pos, start, end in row["rows"] if start <= pos <= end])
        for row in rows if row["selected"]
    ]
    if owned_cases is None:
        if not any(row["graph_mode"] == "FULL" and len({item[0] for item in row["rows"]}) == 2
                   for row in selected):
            raise ValueError("no selected mixed FULL frame")
    else:
        observed = {case for frame in selected if frame["graph_mode"] == "FULL"
                    for case, _, _ in frame["rows"]}
        if observed != owned_cases or any(case not in owned_cases for frame in selected
                                           for case, _, _ in frame["rows"]):
            raise ValueError("unexpected owned cases in the frozen graph trace")
    return selected


def assess(stock_root, candidate_root, target_root=None):
    stock, _, stock_schedule = observations(stock_root, "held-width3")
    candidate, _, candidate_schedule = observations(candidate_root, "held-width3")
    if set(stock) != {"original_csharp", "compact_json"} or set(stock) != set(candidate):
        raise ValueError("missing the original coding and JSON cohort")
    stock_graph = graph_custody(stock_root)
    candidate_graph = graph_custody(candidate_root)
    positions = compare(stock, candidate)
    first = {
        name: next((row for row in rows if not all(row["exact"])), None)
        for name, rows in positions.items()
    }
    geometry = {}
    for name, row in first.items():
        if row is None:
            continue
        pos = row["position"]
        geometry[name] = dict(
            stock=focal_frame(stock_schedule, name, pos),
            candidate=focal_frame(candidate_schedule, name, pos),
            both_full=all(any(frame["graph_mode"] == "FULL" and
                              any(case == name and token == pos for case, _, token in frame["rows"])
                              for frame in arm)
                          for arm in (stock_graph, candidate_graph)),
        )
    result = dict(native_schedule_exact=stock_schedule == candidate_schedule,
                selected_graph_schedule_exact=stock_graph == candidate_graph,
                positions=positions, first_difference=first, first_difference_geometry=geometry)
    if target_root is not None:
        target, _, target_schedule = observations(target_root, "held-target")
        versus_stock = compare(target, stock)
        versus_fixed = compare(target, candidate)
        result["target_schedule"] = target_schedule
        result["against_target"] = {}
        for case in target:
            rows = []
            for original, fixed in zip(versus_stock[case], versus_fixed[case], strict=True):
                if original["position"] != fixed["position"]:
                    raise ValueError("target verification positions did not match")
                rows.append(dict(position=original["position"], stock=original["exact"], fixed=fixed["exact"]))
            result["against_target"][case] = rows
    return result


def assess_long(target_root, candidate_root, *, own_key=False, committed=6):
    target, _, target_schedule = observations(target_root, "held-target", cached_tokens=10880)
    candidate, _, candidate_schedule = observations(candidate_root, "held-width3", cached_tokens=10880)
    if set(target) != set(candidate) or set(target) != {"key", "timestamp"}:
        raise ValueError("missing frozen Key and Timestamp histories")
    owned = {"timestamp", "key"} if own_key else {"timestamp"}
    graph = graph_custody(candidate_root, owned_cases=owned)
    positions = compare(target, candidate)
    frames = {}
    for case, rows in positions.items():
        if len(rows) != committed:
            raise ValueError("unexpected number of committed positions per frozen owner")
        frames[case] = []
        for row in rows:
            pos = row["position"]
            target_frame = focal_frame(target_schedule, case, pos)
            candidate_frame = focal_frame(candidate_schedule, case, pos)
            frames[case].append(dict(position=pos, target=target_frame, verifier=candidate_frame,
                                     verifier_mixed=len(candidate_frame) == 2))
    return dict(cached_tokens_per_request=10880, positions=positions, focal_frames=frames,
                full_owned_frames=sum(frame["graph_mode"] == "FULL" for frame in graph))


def assess_long_peer(stock_root, candidate_root):
    """Measure changes to the unowned peer with verifier geometry held fixed."""
    stock, _, stock_schedule = observations(stock_root, "held-width3", cached_tokens=10880)
    candidate, _, candidate_schedule = observations(candidate_root, "held-width3", cached_tokens=10880)
    if set(stock) != set(candidate) or set(stock) != {"key", "timestamp"}:
        raise ValueError("missing frozen Key and Timestamp histories")
    if stock_schedule != candidate_schedule:
        raise ValueError("native verifier schedules differed")
    stock_graph = graph_custody(stock_root, owned_cases={"timestamp"})
    candidate_graph = graph_custody(candidate_root, owned_cases={"timestamp"})
    if stock_graph != candidate_graph:
        raise ValueError("selected FULL graph schedules differed")
    positions = compare(stock, candidate)
    if any(len(rows) != 6 for rows in positions.values()):
        raise ValueError("expected six committed positions per frozen owner")
    return dict(cached_tokens_per_request=10880, native_schedule=stock_schedule,
                selected_graph_frames=stock_graph, positions=positions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--target", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--long-cache", action="store_true")
    mode.add_argument("--long-peer", action="store_true")
    parser.add_argument("--own-key", action="store_true")
    parser.add_argument("--committed", type=int, choices=(6, 12), default=6)
    args = parser.parse_args()
    if args.committed != 6 and not args.long_cache:
        parser.error("--committed requires --long-cache")
    if args.own_key and not args.long_cache:
        parser.error("--own-key requires --long-cache")
    if args.long_cache:
        if args.target is not None:
            parser.error("for long cache comparison, pass the target-only run as the first path")
        report = assess_long(args.stock, args.candidate, own_key=args.own_key, committed=args.committed)
    elif args.long_peer:
        if args.target is not None:
            parser.error("for long peer comparison, pass only the matched verifier runs")
        report = assess_long_peer(args.stock, args.candidate)
    else:
        report = assess(args.stock, args.candidate, args.target)
    print(json.dumps(report, indent=2))
