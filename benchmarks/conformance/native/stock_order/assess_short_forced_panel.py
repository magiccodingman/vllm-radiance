"""Compare held-out raw logits and head inputs over independently replayed histories."""
import argparse
import json
from pathlib import Path

from assess_expanded_window import data
from assess_integration import load_rows
from assess_passive_state import compare_state, state_rows
from qwen_r9700_lab.diagnostic_contract import authenticate, private_json
from qwen_r9700_lab.forced_history import ForcedHistory
from qwen_r9700_lab.natural_telemetry import exact_native_id, load_steps
from qwen_r9700_lab.qwen4_forced_worker import native_logit_observations


def schedule_signature(schedules, roles):
    """Keep ordered native geometry while dropping random request identifiers."""
    signature = []
    for frame in schedules:
        selected = []
        for row in frame:
            role = next((case for owner, case in roles.items()
                         if exact_native_id(row["request"], owner)), None)
            if role is not None:
                selected.append(dict(case=role, before=row["before"], rows=row["scheduled"],
                                     drafts=row["drafts"], prompt=row["prompt"]))
        if selected:
            signature.append(selected)
    return signature


def focal_frame(schedule, case, position):
    """Find the one native frame that executed the requested case and token."""
    frames = [frame for frame in schedule if any(
        row["case"] == case and row["before"] <= position < row["before"] + row["rows"]
        for row in frame
    )]
    if len(frames) != 1:
        raise ValueError(f"expected one native scheduler frame for {case} at {position}")
    return frames[0]


def observations(root, mode, *, cached_tokens=0):
    streams = data(root)
    receipt = json.loads((root / f"{mode}.json").read_text())
    schedules, _ = load_steps(root / f"{mode}.log")
    owners = ["ie004-" + row["owner"] for row in receipt]
    pairs = sum(all(any(exact_native_id(item["request"], owner) for item in frame)
                    for owner in owners) for frame in schedules)
    if pairs == 0:
        raise ValueError("no two-request scheduler geometry observed")
    result = {}
    for row, owner in zip(receipt, owners, strict=True):
        source = private_json(root / "history" / (row["owner"] + ".json"))
        authenticate(source)
        history = ForcedHistory(tuple(source["prefix"]), tuple(source["suffix"]))
        if not row["exact"] or row["history_sha256"] != history.sha256 or row["cached"] != cached_tokens:
            raise ValueError("short held-out history fidelity failed")
        steps = [native_logit_observations(
            [r for r in stream if exact_native_id(r["request"], owner)], history, row["committed"])
            for stream in streams]
        result[row["case"]] = (history.sha256, list(zip(*steps, strict=True)))
    roles = {owner: row["case"] for row, owner in zip(receipt, owners, strict=True)}
    return result, pairs, schedule_signature(schedules, roles)


def compare(left, right):
    result = {}
    for case, (digest, first) in left.items():
        other, second = right[case]
        if digest != other:
            raise ValueError("held-out histories differ")
        result[case] = [
            dict(position=a[0].position, exact=[x == y for x, y in zip(a, b, strict=True)])
            for a, b in zip(first, second, strict=True)
        ]
    return result


def require_family_window(calls, expected, sites, name):
    if not calls[0] or calls[0] != calls[1]:
        raise ValueError(f"{name} window dispatch differed across ranks")
    coverage = {position: set() for position in expected}
    for call in calls[0]:
        identity = call["site"], call.get("role")
        if call["rows"] not in (4, 8):
            raise ValueError(f"{name} window used unexpected batch geometry")
        for position in call["positions"]:
            if position not in coverage or identity in coverage[position]:
                raise ValueError(f"{name} window has invalid position or duplicate site")
            coverage[position].add(identity)
    if any(len(roles) != sites for roles in coverage.values()):
        raise ValueError(f"{name} window is missing qualified site–position records")
    return {"positions": len(coverage), "sites_per_position": sites, "rank_frames": len(calls[0])}


def require_offset_state(states, position, verifier_offset, *, recurrent=False, layer=2):
    """Reject missing or remapped focal evidence before interpreting parity."""
    if len(states) != 2:
        raise ValueError("expected both tensor-parallel ranks")
    results = []
    for rows in states:
        by_name = {row["boundary"]: row for row in rows if row["position"] == position}
        window = by_name.get(f"layer{layer}-entry-conv-logical-focal")
        if (window is None or window["verifier_offsets"] != [0, verifier_offset]
                or window["equal_bytes"] is None):
            raise ValueError("missing focal logical convolution comparison at the expected offset")
        entry = by_name.get(f"layer{layer}-entry-recurrent-entry", {})
        predecessor = entry.get("materialized_predecessor_equal_bytes")
        if recurrent and predecessor is None:
            raise ValueError("missing materialized recurrent predecessor comparison")
        results.append(dict(convolution_exact=window["equal_bytes"], recurrent_exact=predecessor))
    return results


def compare_focal_components(records, *, layer=2):
    """Report each observed operation and preserve gaps from fused paths."""
    prefix = f"layer{layer}-component-"
    stages = ("post-convolution", "recurrent-output", "core-before-norm",
              "gate-z", "gated-norm", "output-projection")
    arms = {}
    for row in records:
        if not row["boundary"].startswith(prefix) or row["label"] not in ("held-target", "held-width3"):
            continue
        key = row["position"], row["boundary"].removeprefix(prefix), row["label"]
        if key in arms:
            raise ValueError("duplicate focal GDN component")
        arms[key] = row["sha256"]
    result = []
    for position in sorted({position for position, _, _ in arms}):
        for stage in stages:
            target = arms.get((position, stage, "held-target"))
            verifier = arms.get((position, stage, "held-width3"))
            captured = [target is not None, verifier is not None]
            result.append(dict(position=position, stage=stage, captured=captured,
                               equal_bytes=target == verifier if all(captured) else None))
    return result


def compare_norm_replay(records):
    """Compare stock batch output with single-row replay and rank-local projection."""
    prefix = "layer25-component-"
    fields = ("norm-weight", "norm-single-row", "norm-live-row",
              "projection-operand", "projection-rank-local")
    observed = {}
    for row in records:
        arm = row["label"]
        stage = row["boundary"].removeprefix(prefix)
        if not row["boundary"].startswith(prefix) or (
            stage not in (*fields, "norm-effective-row", "norm-fixed-tile")
            and not stage.startswith("norm-same-input-")
        ):
            continue
        if arm not in ("held-target", "held-width3"):
            continue
        key = row["position"], arm, stage
        if key in observed:
            raise ValueError("duplicate layer-25 norm replay measurement")
        observed[key] = row
    result = []
    for position in sorted({position for position, _, _ in observed}):
        target, verifier = [
            {stage: observed[position, arm, stage] for stage in fields
             if (position, arm, stage) in observed}
            for arm in ("held-target", "held-width3")
        ]
        if set(target) != set(fields) or set(verifier) != set(fields):
            raise ValueError("incomplete paired layer-25 norm and rank-local projection capture")
        effective = [observed.get((position, arm, "norm-effective-row"), rows["norm-live-row"])
                     for arm, rows in zip(("held-target", "held-width3"), (target, verifier), strict=True)]
        if any(norm["sha256"] != rows["projection-operand"]["sha256"]
               for norm, rows in zip(effective, (target, verifier), strict=True)):
            raise ValueError("rank-local projection operand did not match the live norm row")
        receipt = dict(
            position=position,
            effective_norm_exact=effective[0]["sha256"] == effective[1]["sha256"],
            fixed_candidate=[row.get("fixed_candidate", False) for row in effective],
            substituted=[(position, arm, "norm-effective-row") in observed
                         for arm in ("held-target", "held-width3")],
            compared={stage: target[stage]["sha256"] == verifier[stage]["sha256"] for stage in fields},
            target_live_matches_single=target["norm-live-row"]["sha256"] == target["norm-single-row"]["sha256"],
            verifier_live_matches_single=verifier["norm-live-row"]["sha256"] == verifier["norm-single-row"]["sha256"],
            rank_local_projection=[
                {key: rows["projection-rank-local"][key]
                 for key in ("shape", "strides", "backend", "reduce_results")}
                for rows in (target, verifier)
            ],
        )
        tiles = [observed.get((position, arm, "norm-fixed-tile"))
                 for arm in ("held-target", "held-width3")]
        if any(tile is not None for tile in tiles):
            if any(tile is None for tile in tiles):
                raise ValueError("incomplete paired fixed-tile normalization capture")
            receipt["fixed_tile"] = [
                dict(rows_per_block=tile["rows_per_block"],
                     stock_rows_per_block=tile["stock_rows_per_block"],
                     matches_single=tile["sha256"] == rows["norm-single-row"]["sha256"],
                     matches_live=tile["sha256"] == rows["norm-live-row"]["sha256"])
                for tile, rows in zip(tiles, (target, verifier), strict=True)
            ]
            receipt["fixed_tile_cross_arm_exact"] = tiles[0]["sha256"] == tiles[1]["sha256"]
        matrix = []
        for arm, rows in (("held-target", target), ("held-width3", verifier)):
            for width in (1, 2, 4, 8):
                stock = observed.get((position, arm, f"norm-same-input-stock-{width}"))
                fixed = observed.get((position, arm, f"norm-same-input-fixed-{width}"))
                if stock is None and fixed is None:
                    continue
                if stock is None or fixed is None:
                    raise ValueError("incomplete fixed-input geometry comparison")
                matrix.append(dict(arm=arm, width=width,
                                   stock_matches_single=stock["sha256"] == rows["norm-single-row"]["sha256"],
                                   fixed_matches_single=fixed["sha256"] == rows["norm-single-row"]["sha256"]))
        if matrix:
            if len(matrix) != 8:
                raise ValueError("fixed-input norm matrix is missing a batch geometry")
            receipt["same_input_matrix"] = matrix
        result.append(receipt)
    return result


def assess_norm_intervention(result, position):
    """Grade only the frozen single-rank substitution and preserve negative results."""
    receipt = result.get("gdn_norm_replay_by_rank", [])
    receipt = [[row for row in rows if row["position"] == position] for rows in receipt]
    if len(receipt) != 2 or any(len(rows) != 1 for rows in receipt):
        raise ValueError("expected one focal norm replay receipt on each rank")
    ranks = [rows[0] for rows in receipt]
    if [row["substituted"] for row in ranks] != [[False, True], [False, False]]:
        raise ValueError("norm intervention did not affect only verifier rank zero")
    if not all(row["effective_norm_exact"] and row["compared"]["norm-weight"] for row in ranks):
        raise ValueError("effective focal normalization did not match the target")
    reference = result["frozen_control"]["new_verifier_vs_frozen_target"]["short_csharp"]
    peer = result["positions_vs_unmodified_width3"]["language_neutral"]
    focal, = [row for row in reference if row["position"] == position]
    return dict(
        focal_logit_and_heads_exact=focal["exact"],
        fixed_candidate=ranks[0]["fixed_candidate"][1],
        same_target_schedule=result["schedule_exact_vs_prior"]["target"],
        same_verifier_schedule=result["schedule_exact_vs_prior"]["width3"],
        paired_target_matches_frozen=next(
            row["exact"] for row in result["frozen_control"]["new_target_vs_frozen_target"]["short_csharp"]
            if row["position"] == position
        ),
        peer_exact=sum(all(row["exact"]) for row in peer),
        peer_compared=len(peer),
    )


def evaluate(root, prior=None, *, require_shared=False, require_hc_family=False, require_window=False, frozen=None):
    eager, eager_pairs, eager_schedule = observations(root, "held-target")
    spec, spec_pairs, spec_schedule = observations(root, "held-width3")
    result = dict(two_owner_scheduler_frames=[eager_pairs, spec_pairs], positions=compare(eager, spec),
                  schedules={"target": eager_schedule, "width3": spec_schedule})
    if prior is not None:
        prior_eager, prior_eager_pairs, prior_eager_schedule = observations(prior, "held-target")
        prior_spec, prior_spec_pairs, prior_spec_schedule = observations(prior, "held-width3")
        result["prior_two_owner_scheduler_frames"] = [prior_eager_pairs, prior_spec_pairs]
        result["schedule_exact_vs_prior"] = {
            "target": prior_eager_schedule == eager_schedule, "width3": prior_spec_schedule == spec_schedule,
        }
        result["target_positions_vs_prior_target"] = compare(prior_eager, eager)
        result["positions_vs_unmodified_width3"] = compare(prior_spec, spec)
    if frozen is not None:
        frozen_target, _, frozen_target_schedule = observations(frozen, "held-target")
        frozen_verifier, _, frozen_verifier_schedule = observations(frozen, "held-width3")
        result["frozen_control"] = {
            "target_schedule_matches": frozen_target_schedule == eager_schedule,
            "verifier_schedule_matches": frozen_verifier_schedule == spec_schedule,
            "new_target_vs_frozen_target": compare(frozen_target, eager),
            "new_verifier_vs_frozen_target": compare(frozen_target, spec),
            "new_verifier_vs_frozen_verifier": compare(frozen_verifier, spec),
        }
    states = []
    layers = []
    layers_by_position = []
    components = []
    layer22_components = []
    layer25_components = []
    norm_replay = []
    for rank in range(2):
        captures = root / "captures"
        records = load_rows(captures / f"ie017-gdn-rank{rank}.jsonl")
        components.append(compare_focal_components(records))
        layer22_components.append(compare_focal_components(records, layer=22))
        layer25_components.append(compare_focal_components(records, layer=25))
        norm_replay.append(compare_norm_replay(records))
        states.append(compare_state(state_rows(records, "held-target"),
                                    state_rows(records, "held-width3")))
        boundaries = load_rows(captures / f"ie017-dispatch-rank{rank}.jsonl")
        observed = [
            {(row["position"], row["layer"], row["boundary"]): row["sha256"]
             for row in boundaries if row["label"] == label}
            for label in ("held-target", "held-width3")
        ]
        left, right = observed
        common = [key for key in left if key in right]
        layers.append(dict(compared=len(common),
                           first_different=next((key for key in common if left[key] != right[key]), None)))
        per_position = {}
        for position in sorted({key[0] for arm in observed for key in arm}):
            selected = [key for key in common if key[0] == position]
            per_position[position] = dict(
                compared=len(selected),
                target_captured=sum(key[0] == position for key in left),
                verifier_captured=sum(key[0] == position for key in right),
                first_different=next((key for key in selected if left[key] != right[key]), None),
            )
        layers_by_position.append(per_position)
    if require_shared:
        dispatch = [load_rows(root / "captures" / f"ie024-held-shared-rank{rank}.jsonl") for rank in range(2)]
        if (dispatch[0] != dispatch[1] or len(dispatch[0]) != 40
                or len({row["site"] for row in dispatch[0] if row["rows"] == 8}) != 40):
            raise ValueError("shared-family dispatch must cover 40 distinct M8 sites on both ranks")
        result["shared_family_dispatch"] = dispatch[0]
    if require_hc_family:
        calls = [load_rows(root / "captures" / f"ie024-held-hc-rank{rank}.jsonl") for rank in range(2)]
        roles = {(row["site"], row["role"]) for row in calls[0] if row["rows"] == 8}
        if calls[0] != calls[1] or len(roles) != len(calls[0]) or not {(4, "attn"), (31, "attn")} <= roles:
            raise ValueError("incomplete HC-family dispatch across both verifier ranks")
        result["hc_family_dispatch"] = calls[0]
    if require_window:
        expected = [row["position"] for row in result["positions"]["short_csharp"][1:]]
        result["projection_window"] = {}
        for name, count in (("hc", 78), ("shared", 40)):
            calls = [load_rows(root / "captures" / f"ie024-held-{name}-rank{rank}.jsonl") for rank in range(2)]
            result["projection_window"][name] = require_family_window(calls, expected, count, name)
    if any(len(positions) > 1 for positions in layers_by_position):
        result["model_boundaries_by_position_and_rank"] = layers_by_position
    if any(norm_replay):
        result["gdn_norm_replay_by_rank"] = norm_replay
    if any(layer22_components):
        result["gdn_layer22_components_by_rank"] = layer22_components
    if any(layer25_components):
        result["gdn_layer25_components_by_rank"] = layer25_components
    if any(components):
        result["gdn_components_by_rank"] = components
    return dict(result, state_by_rank=states, model_boundaries_by_rank=layers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prior-width3", type=Path)
    parser.add_argument("--frozen-control", type=Path)
    parser.add_argument("--require-shared-family", action="store_true")
    parser.add_argument("--require-hc-family", action="store_true")
    parser.add_argument("--require-window", action="store_true")
    parser.add_argument("--require-offset-state", type=int, nargs=2, metavar=("POSITION", "OFFSET"))
    parser.add_argument("--require-recurrent-predecessor", action="store_true")
    parser.add_argument("--require-layer25-state", action="store_true")
    parser.add_argument("--assess-norm-intervention", action="store_true")
    args = parser.parse_args()
    if (args.require_recurrent_predecessor or args.require_layer25_state) and args.require_offset_state is None:
        parser.error("recurrent and layer-25 state checks require --require-offset-state")
    if args.assess_norm_intervention and not (args.require_offset_state and args.frozen_control and args.prior_width3):
        parser.error("norm intervention assessment requires an offset and both frozen controls")
    result = evaluate(args.directory, args.prior_width3, require_shared=args.require_shared_family,
                              require_hc_family=args.require_hc_family, require_window=args.require_window,
                              frozen=args.frozen_control)
    if args.require_offset_state is not None:
        position, _ = args.require_offset_state
        result["focal_scheduler_frames"] = {
            mode: focal_frame(schedule, "short_csharp", position)
            for mode, schedule in result["schedules"].items()
        }
        result["focal_state_by_rank"] = require_offset_state(
            result["state_by_rank"], *args.require_offset_state,
            recurrent=args.require_recurrent_predecessor,
        )
    if args.require_layer25_state:
        result["layer25_focal_state_by_rank"] = require_offset_state(
            result["state_by_rank"], *args.require_offset_state,
            recurrent=args.require_recurrent_predecessor, layer=25,
        )
    if args.assess_norm_intervention:
        result["norm_intervention"] = assess_norm_intervention(result, args.require_offset_state[0])
    print(json.dumps(result, indent=2))
