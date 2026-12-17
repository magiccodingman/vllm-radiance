"""Grade a fresh stock held-out bracket using authenticated device packet receipts."""

import argparse
import json
from pathlib import Path


TASKS = ("csharp-dictionary", "idempotent-event")
BLOCK_ZERO_SITES = (
    "layer_input", "mix_input", "hc_norm", "hc_down", "hc_silu", "hc_up",
    "attention_input", "attention_result", "mlp.attention_injection",
    "mlp.residual_in", "mlp.pre_combine", "mlp.residual_out", "mlp.norm",
    "mlp.down", "mlp.silu", "mlp.up", "mlp.input", "mlp.injection",
)


def read(path):
    return json.loads(path.read_text())


def packets(observer, rank):
    return [read(path) for path in sorted(observer.glob(f"packet-rank-{rank}-step-*.json"))]


def opening(packet, slot):
    start, stop = packet["query_starts"][slot:slot + 2]
    return {
        "positions": packet["positions"][start:stop],
        "input_hmac": packet["input_hmac"][slot],
        "proposal_hmac": packet["proposal_hmac"][slot],
        "seed_hmac": packet["seed_hmac"][slot],
    }


def assess(root, tasks=TASKS, *, report_unmatched=False):
    stream = read(root / "restored-stream.json")
    if not (stream["done"] and stream["content_chunks"] and stream["finish_events"]):
        raise ValueError("experimental endpoint restoration is unverified")
    panel = root / "panel-1"
    waves = ("off-before", "on", "off-after")
    reports = {wave: read(panel / f"{wave}.json") for wave in waves}
    if any(set(case["fields"]) != set(tasks)
           for report in reports.values() for case in report["cases"].values()):
        raise ValueError("stock wire task names do not match the declared pair")
    positions = {wave: read(panel / f"{wave}-positions.json") for wave in waves}
    if not all(report["stable_solo"] for report in reports.values()):
        raise ValueError("unstable solo history")
    if any(report["comparisons"] != reports["on"]["comparisons"] for report in reports.values()):
        raise ValueError("observer altered the solo/paired comparison result")
    if not all(rows == positions["on"] for rows in positions.values()):
        raise ValueError("observer altered a returned position")
    left, right = [packets(panel / "observer", rank) for rank in (0, 1)]
    if not left or len(left) != len(right):
        raise ValueError("paired-rank ownership evidence is incomplete")
    first_solo, first_pair = {}, {}
    pair_counts = {}
    for step, (a, b) in enumerate(zip(left, right, strict=True)):
        if (a["rank"], b["rank"], a["step"], b["step"]) != (0, 1, step, step):
            raise ValueError("packet receipt chronology changed")
        for key in ("owners", "query_starts", "real_rows", "padded_rows", "positions",
                    "input_hmac", "proposal_hmac", "seed_hmac", "graph_mode", "status"):
            if a[key] != b[key]:
                raise ValueError(f"rank disagreement at step {step} for {key}")
        if a["graph_mode"] != "NONE" or a["status"] != "host_fixed_width":
            raise ValueError("unexpected verifier execution mode")
        owners = tuple(a["owners"])
        if len(owners) == 1 and not first_pair:
            first_solo.setdefault(owners[0], a)
        if len(owners) == 2:
            if len(set(owners)) != 2 or a["query_starts"] != [0, 4, 8]:
                raise ValueError("expected a genuine two-owner M8 verifier batch")
            first_pair.setdefault(owners, a)
            pair_counts[owners] = pair_counts.get(owners, 0) + 1
    if len(first_solo) != 2 or len(first_pair) != 2:
        raise ValueError("expected two solo owners followed by two independent paired waves")
    solo = list(first_solo.values())
    paired = list(first_pair.values())
    ordered_tasks = (tasks, tasks[::-1])
    comparisons = {}
    for index, task in enumerate(tasks):
        baseline = opening(solo[index], 0)
        comparisons[task] = []
        for wave, order in enumerate(ordered_tasks):
            slot = order.index(task)
            candidate = opening(paired[wave], slot)
            mismatches = [
                key for key in ("positions", "seed_hmac", "proposal_hmac", "input_hmac")
                if candidate[key] != baseline[key]
            ]
            if not report_unmatched and any(key != "input_hmac" for key in mismatches):
                raise ValueError("peer placement did not preserve the first seed, proposal and position")
            row = dict(slot=slot, positions=candidate["positions"], input_exact="input_hmac" not in mismatches)
            if report_unmatched:
                row.update(solo_step=solo[index]["step"], mixed_step=paired[wave]["step"],
                           mismatched_inputs=mismatches, admitted=not mismatches)
            comparisons[task].append(row)
    return dict(restored_stream=stream, observer_wire_parity=True, packets_per_rank=len(left),
                paired_packets=list(pair_counts.values()), first_verifier_rows=comparisons,
                stock_comparisons=reports["on"]["comparisons"])


def trace(root, stock, *, dictionary=False, frontier=None, coalescing=False):
    tasks = ("csharp-checked", "csharp-coalesce") if coalescing else TASKS
    report = assess(root, tasks, report_unmatched=coalescing)
    baseline = assess(stock, tasks, report_unmatched=coalescing)
    if coalescing and not all(cell["admitted"] for cell in baseline["first_verifier_rows"]["csharp-coalesce"]):
        raise ValueError("coalescing verifier rows lack matched inputs")
    for key in ("packets_per_rank", "paired_packets", "first_verifier_rows", "stock_comparisons"):
        if report[key] != baseline[key]:
            raise ValueError(f"focused capture changed the stock bracket at {key}")
    for wave in ("off-before", "on", "off-after"):
        suffix = f"panel-1/{wave}-positions.json"
        if (root / suffix).read_bytes() != (stock / suffix).read_bytes():
            raise ValueError(f"focused capture changed stock positional wire for {wave}")

    observer = root / "panel-1/observer"
    result = {}
    for rank in (0, 1):
        if coalescing:
            layouts, first_position = ((3, 0, 4), (6, 1, 8), (12, 0, 8), (21, 0, 4)), 32
        elif dictionary:
            layouts, first_position = ((1, 0, 4), (7, 0, 8), (11, 1, 8), (15, 0, 4)), 46
        else:
            layouts, first_position = ((3, 0, 4), (6, 1, 8), (10, 0, 8)), 45
        positions = list(range(first_position, first_position + 4))
        exits, verifiers, witnesses = [], [], []
        for step, slot, rows in layouts:
            packet = read(observer / f"packet-rank-{rank}-step-{step:03}.json")
            current = opening(packet, slot)
            witnesses.append(current)
            expected = {"rank": rank, "step": step, "slot": slot}
            actual = read(observer / f"target-verifier-rank-{rank}-step-{step:03}.json")
            if (any(actual[k] != v for k, v in expected.items())
                    or actual["owner"] != packet["owners"][slot]
                    or current["positions"] != positions
                    or packet["real_rows"] != rows):
                raise ValueError("held-out verifier receipt lost focal geometry")
            verifiers.append(actual)
            sites = []
            for layer in range(40):
                site = f"exit.{layer:02d}.block"
                item = read(observer / f"heldout-{site}-rank-{rank}-step-{step:03}.json")
                if (any(item[k] != v for k, v in expected.items()) or item["site"] != site
                        or len(item["sha256"]) != 4):
                    raise ValueError(f"invalid held-out decoder exit receipt at {site}")
                sites.append(item["sha256"])
            exits.append(sites)
        if any(witness != witnesses[0] for witness in witnesses[1:]):
            raise ValueError("the focused verifier packets have different inputs")
        comparisons = []
        for index in range(1, len(layouts)):
            differences = {
                layer: [first_position + row for row, (a, b) in enumerate(zip(left, right, strict=True))
                        if a != b]
                for layer, (left, right) in enumerate(zip(exits[0], exits[index], strict=True))
                if left != right
            }
            comparisons.append(dict(mixed_slot=layouts[index][1], different_exits=differences,
                                    raw_target_logits_exact=verifiers[0]["hashes"]["target_logits"]
                                    == verifiers[index]["hashes"]["target_logits"],
                                    verifier_hidden_exact=verifiers[0]["hashes"]["hidden"]
                                    == verifiers[index]["hashes"]["hidden"],
                                    sampled_ids_exact=verifiers[0]["hashes"]["sampled_ids"]
                                    == verifiers[index]["hashes"]["sampled_ids"]))
        if dictionary or coalescing:
            for index, comparison in enumerate(comparisons, 1):
                comparison.update(
                    step=layouts[index][0],
                    rows=layouts[index][2],
                    accepted_wire_exact=all(verifiers[index][key] == verifiers[0][key]
                                           for key in ("accepted_wire_hmac", "sampled_count", "rejected_count")),
                )
        if frontier is not None:
            controls = []
            for step, slot, _ in layouts:
                values = {}
                for name in BLOCK_ZERO_SITES:
                    site = f"successor.layer0.{name}"
                    item = read(observer / f"heldout-{site}-rank-{rank}-step-{step:03}.json")
                    hashes = item["sha256"]
                    if len(hashes) != 4 or item != dict(rank=rank, step=step, slot=slot, site=site, sha256=hashes):
                        raise ValueError(f"invalid block-zero receipt for {site}")
                    values[name] = hashes
                controls.append(values)
            for comparison, values in zip(comparisons, controls[1:], strict=True):
                comparison["block_zero_boundary_differences"] = [
                    dict(site=name, positions=[first_position + i for i, (left, right) in enumerate(
                        zip(controls[0][name], values[name], strict=True)) if left != right])
                    for name in BLOCK_ZERO_SITES if controls[0][name] != values[name]
                ]
        result[rank] = comparisons
    name = "focused_coalescing_trace" if coalescing else (
        "focused_dictionary_trace" if dictionary else "focused_event_trace"
    )
    report[name] = result
    if frontier is not None:
        baseline = read(frontier)[name]
        for rank, cases in result.items():
            unchanged = [{key: value for key, value in cell.items()
                          if key != "block_zero_boundary_differences"} for cell in cases]
            if json.loads(json.dumps(unchanged)) != baseline[str(rank)]:
                raise ValueError("the added frontier observer changed the established stock trace")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stock", type=Path)
    witness = parser.add_mutually_exclusive_group()
    witness.add_argument("--dictionary", action="store_true")
    witness.add_argument("--coalescing", action="store_true")
    parser.add_argument("--frontier-baseline", type=Path)
    parser.add_argument("--holdout-tasks", nargs=2, metavar=("FIRST", "SECOND"),
                        help="Names in launch order for a fresh stock bracket")
    parser.add_argument("--report-unmatched", action="store_true",
                        help="Report rejected focal rows alongside exact matches in a fresh bracket")
    args = parser.parse_args()
    if args.report_unmatched and args.stock:
        parser.error("unmatched rows are only reportable in a fresh stock bracket")
    if args.holdout_tasks and (args.stock or len(set(args.holdout_tasks)) != 2):
        parser.error("choose two distinct tasks for a fresh stock bracket")
    if (args.dictionary or args.coalescing) and not args.stock:
        parser.error("a focused witness requires --stock")
    if args.frontier_baseline and not (args.dictionary or args.coalescing):
        parser.error("--frontier-baseline requires --dictionary or --coalescing")
    report = (trace(args.root, args.stock, dictionary=args.dictionary, frontier=args.frontier_baseline,
                    coalescing=args.coalescing)
              if args.stock else assess(args.root, tuple(args.holdout_tasks or TASKS),
                                        report_unmatched=args.report_unmatched))
    print(json.dumps(report, indent=2))
