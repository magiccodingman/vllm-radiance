"""Check scheduling and wire fidelity before comparing deferred hidden-state hashes."""
import json
from pathlib import Path
import sys

from qwen_r9700_lab.diagnostic_contract import authenticate, private_json
from qwen_r9700_lab.forced_history import ForcedHistory
from qwen_r9700_lab.natural_telemetry import exact_native_id, load_steps, request_telemetry
from qwen_r9700_lab.qwen4_forced_worker import native_logit_observations


LABELS = ("off-0", "on-0", "on-1", "off-1")


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def paired_replay(lane, tag, telemetry, heads):
    response = json.loads((lane / f"{tag}.json").read_text())
    if len(response) != 2:
        raise ValueError("expected two forced request receipts")
    identities = ["ie004-" + row["key"] for row in response]
    steps = load_steps(lane / f"{tag}.log")
    signatures, prefill = [], []
    for i, receipt in enumerate(response):
        plan = private_json(lane / "history" / f'{receipt["key"]}.json')
        authenticate(plan)
        history = ForcedHistory(tuple(plan["prefix"]), tuple(plan["suffix"]))
        if (receipt["history_sha256"] != history.sha256 or receipt["tokens"] != list(history.suffix[:6])
                or receipt["cached"] != 10880 or not receipt["exact"]):
            raise ValueError("forced committed history or prefix-cache check failed")
        traces = request_telemetry(identities[i], identities[1 - i], *steps)
        schedule = [
            [(next((j for j, req in enumerate(identities) if exact_native_id(row["request"], req)), -1),
              row["before"], row["scheduled"], row["drafts"], row["prompt"]) for row in step["rows"]]
            for step in traces["schedule"]
        ]
        prefill.append([step for step in schedule if any(row[:2] == (i, 10880) for row in step)])
        native = native_logit_observations(
            [r for r in telemetry if exact_native_id(r["request"], identities[i])], history, 6)
        head_rows = [
            [(o.position, o.value_sha256) for o in native_logit_observations(
                [r for r in head if exact_native_id(r["request"], identities[i])], history, 6)]
            for head in heads
        ]
        signatures.append((history.sha256, receipt["tokens"], receipt["wire_text"],
                           receipt["finish"], schedule, head_rows,
                           [(o.position, o.value_sha256) for o in native]))
    return signatures, prefill, identities[0]


def frames(lane, tag, focal, prefill, expected_rows, position):
    focal_prefill, = prefill[0]
    geometry = [step[2] for step in focal_prefill]
    if sorted(geometry) != sorted([1417, expected_rows]):
        raise ValueError("capture does not match the authenticated schedule")
    retained = []
    for rank in (0, 1):
        packet = rows(lane / "captures" / f"{tag}-rank-{rank}.jsonl")
        if not packet or packet[0].get("observed_position") != position:
            raise ValueError("focal logical position was not captured")
        if any(row["request"] != focal or row["geometry"] != geometry for row in packet):
            raise ValueError("mixed owner or geometry in deferred capture")
        boundary = [(row["stage"], row["shape"], row["sha256"]) for row in packet[1:]]
        if not boundary or len({name for name, *_ in boundary}) != len(boundary):
            raise ValueError("empty or duplicate observed boundaries")
        routes = {row["stage"]: [row["route"], row["backend"]]
                  for row in packet if "route" in row}
        checkpoints = {row["stage"]: row["checkpoints"] for row in packet if "checkpoints" in row}
        path = lane / "captures" / f"{tag}-prepared-rank-{rank}.json"
        prepared = json.loads(path.read_text()) if path.exists() else None
        if checkpoints and (prepared is None or set(prepared) not in ({"q", "k", "v", "g", "beta"}, {"qkv", "a", "b"})
                            or any(v["shape"][0] != 1417 for v in prepared.values())):
            raise ValueError("missing complete prepared operand evidence")
        retained.append((boundary, routes, checkpoints, prepared))
    return retained


def assess(lane, expected_rows, position):
    raw = lane / "evidence/raw-logits.jsonl"
    telemetry = rows(raw) if raw.exists() else []
    heads = [rows(path) if path.exists() else []
             for rank in (0, 1)
             for path in [lane / "evidence" / f"head-input-rank-{rank}.jsonl"]]
    accepted, captures, output = {}, {}, {}
    for tag in LABELS:
        marker = lane / f"{tag}.exit"
        item = output[tag] = {"exit": int(marker.read_text()) if marker.exists() else None}
        if item["exit"] != 0:
            continue
        try:
            signature, prefill, focal = paired_replay(lane, tag, telemetry, heads)
            item["prefill_rows_in_native_order"] = [[r[2] for r in s] for s in prefill[0]]
            accepted[tag] = signature
            if tag.startswith("on-") and list((lane / "captures").glob(f"{tag}-rank-*.jsonl")):
                captures[tag] = frames(lane, tag, focal, prefill, expected_rows, position)
        except ValueError as exc:
            item["validation_error"] = str(exc)
    qualified = {}
    for tag, packet in captures.items():
        matches = [off for off in accepted if off.startswith("off-") and accepted[off] == accepted[tag]]
        output[tag]["exact_probe_off_matches"] = matches
        if matches:
            qualified[tag] = (accepted[tag], packet)
    return output, qualified


def main(root, position=12296):
    result, qualified = {}, {}
    for name, expected in (("target", 1), ("width-three", 4)):
        result[name], qualified[name] = assess(root / name, expected, position)
    comparisons = []
    for left, (left_sig, a) in qualified["target"].items():
        for right, (right_sig, b) in qualified["width-three"].items():
            if [role[:2] for role in left_sig] != [role[:2] for role in right_sig]:
                raise ValueError("cross-mode capture does not have the same committed histories")
            ranks = []
            for (ref, left_routes, left_checkpoints, left_prepared), (
                probe, right_routes, right_checkpoints, right_prepared
            ) in zip(a, b, strict=True):
                if [x[0] for x in ref] != [x[0] for x in probe]:
                    raise ValueError("the same ordered boundaries are required")
                shape_differences = {}
                equality = {}
                for u, v in zip(ref, probe, strict=True):
                    stage, shape, value = u
                    if shape != v[1]:
                        if stage not in {"gdn:conv-entry", "selector:logical-pages",
                                         "selector:key-bytes", "selector:scores"}:
                            raise ValueError("unexpected difference in a sampled tensor ABI")
                        shape_differences[stage] = [shape, v[1]]
                        equality[stage] = None
                    else:
                        equality[stage] = value == v[2]
                comparison = {stage: match for stage, match in equality.items() if stage.startswith("gdn:")}
                rank_result = {
                    "compared_boundaries": len(equality) - len(shape_differences),
                    "first_observed_difference": next((stage for stage, match in equality.items() if match is False), None),
                }
                if comparison:
                    rank_result["gdn_component_equality"] = comparison
                    rank_result["gdn_incomparable_state_shapes"] = shape_differences
                    rank_result["gdn_target_route"] = left_routes
                    rank_result["gdn_verifier_route"] = right_routes
                if left_prepared is not None and right_prepared is not None:
                    rank_result["gdn_checkpoint_routes"] = [
                        {key: left_checkpoints[key] for key in sorted(left_checkpoints)},
                        {key: right_checkpoints[key] for key in sorted(right_checkpoints)},
                    ]
                    if left_prepared.keys() != right_prepared.keys():
                        raise ValueError("incompatible complete chunk evidence")
                    rank_result["complete_chunk_equal"] = {
                        key: val == right_prepared[key] for key, val in left_prepared.items()
                    }
                    if all("row_sha256" in v for side in (left_prepared, right_prepared) for v in side.values()):
                        indices = {
                            key: [i for i, (x, y) in enumerate(zip(val["row_sha256"],
                                  right_prepared[key]["row_sha256"], strict=True)) if x != y]
                            for key, val in left_prepared.items()
                        }
                        rank_result["complete_chunk_row_differences"] = {
                            key: {"count": len(v), "first": v[0] if v else None} for key, v in indices.items()
                        }
                if any(stage.startswith("qsa35:") for stage in equality):
                    rank_result["layer35_component_equality"] = {
                        stage: match for stage, match in equality.items()
                        if stage.startswith(("35:", "qsa35:", "36:"))
                    }
                ranks.append(rank_result)
            differing_positions = []
            head_differences = []
            for x, y in zip(left_sig, right_sig, strict=True):
                if [p for p, _ in x[-1]] != [p for p, _ in y[-1]]:
                    raise ValueError("cross-mode logit histories cover different positions")
                differing_positions.append([a[0] for a, b in zip(x[-1], y[-1], strict=True) if a != b])
                head_differences.append([
                    [a[0] for a, b in zip(l, r, strict=True) if a != b]
                    for l, r in zip(x[-2], y[-2], strict=True)
                ])
            comparisons.append({"target": left, "width_three": right, "ranks": ranks,
                                "head_input_differing_positions_by_peer_and_rank": head_differences,
                                "full_logit_differing_positions_by_peer": differing_positions})
    result["fidelity_verified_cross_mode_comparisons"] = comparisons
    return result


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]), *[int(s) for s in sys.argv[2:]]), indent=2))
