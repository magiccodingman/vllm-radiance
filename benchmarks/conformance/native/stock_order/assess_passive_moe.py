"""Check layer-scoped MoE observations against the native verifier schedule."""
import argparse
import json
from pathlib import Path

from assess_expanded_window import compare_peer, data
from assess_integration import collect, controls, load_rows, peer
from assess_passive_state import compare_boundaries
from qwen_r9700_lab.natural_telemetry import exact_native_id, load_steps


LABELS = ("solo-layer23-trace", "mixed-layer23-trace")
POSITION = 12297
ARRIVAL_SWEEP = (
    "mixed-layer23-repeat-zero-trace",
    "mixed-layer23-repeat-peer-first-trace",
    "mixed-layer23-repeat-focal-first-trace",
)


def schedule_geometry(root, label, position):
    receipt = json.loads((root / f"{label}.json").read_text())
    owner = "ie004-" + receipt[-1]["key"]
    schedule, _ = load_steps(root / f"{label}.log")
    matches = []
    for frame in schedule:
        focal = next((row for row in frame if exact_native_id(row["request"], owner)
                      and row["before"] <= position < row["before"] + row["scheduled"]), None)
        if focal is not None:
            matches.append(dict(total_rows=sum(row["scheduled"] for row in frame),
                                owners=len(frame), focal_rows=focal["scheduled"],
                                draft_rows=focal["drafts"],
                                width3_owners=sum(row["scheduled"] == 4 and row["drafts"] == 3
                                                  for row in frame)))
    match, = matches
    return match


def select_arrival_case(root, position):
    """Select the first two-owner width-three geometry before reading numerics."""
    candidates = {name: schedule_geometry(root, name, position) for name in ARRIVAL_SWEEP}
    match = next((name for name, geometry in candidates.items()
                  if geometry["owners"] == geometry["width3_owners"] == 2), None)
    if match is None:
        raise ValueError(f"no matched two-owner width-three arrival case: {candidates}")
    return match, candidates


def stages(rows, label):
    results = {}
    for row in rows:
        if row["label"] != label or not row["boundary"].startswith("moe-followon-"):
            continue
        name = row["boundary"]
        if name in results:
            raise ValueError("ambiguous layer-scoped MoE observation")
        results[name] = row["sha256"]
    return results


def evaluate(root, *, position=POSITION, require_window=False, mixed_label=LABELS[1], require_family_window=False):
    labels = (LABELS[0], mixed_label)
    geometry = [schedule_geometry(root, label, position) for label in labels]
    if [(x["focal_rows"], x["draft_rows"]) for x in geometry] != [(4, 3), (4, 3)]:
        raise ValueError("incompatible width-three focal geometry")
    if ([x["owners"] for x in geometry] != [1, 2]
            or [x["width3_owners"] for x in geometry] != [1, 2]):
        raise ValueError("the mixed verifier did not schedule a second width-three owner")
    streams = data(root)
    comparison = controls(*(collect(root, label, streams) for label in labels))
    result = []
    for rank in range(2):
        traces = load_rows(root / "captures" / f"ie017-gdn-rank{rank}.jsonl")
        solo, mixed = [stages(traces, label) for label in labels]
        if not {"moe-followon-router-logits", "moe-followon-routed-output-local"} <= solo.keys() & mixed.keys():
            raise ValueError("missing router or pre-combination routed evidence")
        result.append({name: (solo[name] == mixed[name] if name in solo and name in mixed else None)
                       for name in sorted(solo.keys() | mixed.keys())})
    outcome = dict(position=position, geometry=geometry, logits=comparison, stages_by_rank=result)
    candidate = "mixed-layer23-candidate-trace"
    if (root / f"{candidate}.json").is_file():
        observed_geometry = schedule_geometry(root, candidate, position)
        if observed_geometry != geometry[1]:
            raise ValueError("candidate mixed schedule changed")
        outcome["candidate_vs_solo"] = controls(
            collect(root, LABELS[0], streams), collect(root, candidate, streams))
        outcome["candidate_key_vs_stock"] = compare_peer(
            peer(root, mixed_label, streams), peer(root, candidate, streams))
        outcome["candidate_stages_vs_solo_by_rank"] = []
        outcome["candidate_boundaries_vs_solo_by_rank"] = []
        dispatch_paths = [root / "captures" / f"ie024-shared-window-rank{rank}.jsonl"
                          for rank in range(2)]
        if require_family_window:
            from assess_short_forced_panel import require_family_window as validate_family

            dispatch = [load_rows(path) for path in dispatch_paths]
            outcome["shared_family_dispatch"] = validate_family(
                dispatch, range(POSITION, POSITION + 5), 40, "Timestamp shared")
        elif require_window or any(path.is_file() for path in dispatch_paths):
            dispatch = [load_rows(path) for path in dispatch_paths]
            if dispatch[0] != dispatch[1]:
                raise ValueError("shared window dispatch differed across ranks")
            positions = [position for row in dispatch[0] for position in row["positions"]
                         if row["site"] == 23 and row["rows"] in (4, 8)]
            if sorted(positions) != list(range(POSITION, POSITION + 5)):
                raise ValueError("shared window did not cover each owned position exactly once")
            outcome["shared_dispatch"] = dispatch[0]
        for rank in range(2):
            traces = load_rows(root / "captures" / f"ie017-gdn-rank{rank}.jsonl")
            solo, changed = [stages(traces, label) for label in (LABELS[0], candidate)]
            if "moe-followon-shared-gate-up-effective" not in solo.keys() & changed.keys():
                raise ValueError("missing effective shared candidate projection")
            outcome["candidate_stages_vs_solo_by_rank"].append(
                {name: solo[name] == changed[name] for name in sorted(solo.keys() & changed.keys())})
            boundaries = load_rows(root / "captures" / f"ie017-dispatch-rank{rank}.jsonl")
            outcome["candidate_boundaries_vs_solo_by_rank"].append({
                str(position): compare_boundaries(
                    [row for row in boundaries if row["position"] == position],
                    (LABELS[0], candidate))
                for position in range(POSITION, POSITION + 5)
            })
    elif require_window or require_family_window:
        raise ValueError("missing mixed window candidate request receipt")
    return outcome


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--require-window", action="store_true")
    parser.add_argument("--require-family-window", action="store_true")
    parser.add_argument("--position", type=int, default=POSITION)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--mixed-label", default=LABELS[1])
    modes.add_argument("--arrival-sweep", action="store_true")
    args = parser.parse_args()
    cases = None
    if args.arrival_sweep:
        args.mixed_label, cases = select_arrival_case(args.directory, args.position)
    result = evaluate(args.directory, position=args.position, require_window=args.require_window,
                      mixed_label=args.mixed_label, require_family_window=args.require_family_window)
    if cases is not None:
        result["arrival_sweep"] = dict(selected=args.mixed_label, geometry=cases)
    print(json.dumps(result, indent=2))
