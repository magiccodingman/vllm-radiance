"""Trace the state published by prefill to the next FULL verifier read."""
import argparse
import json
from pathlib import Path

from assess_graph_layer_receipt import compare
from assess_graph_norm_dispatch import read_rows
from qwen_r9700_lab.diagnostic_contract import require_sha
from qwen_r9700_lab.natural_telemetry import exact_native_id, load_steps


def assess(root, control, position, *, require_operands=False, require_activations=False, boundary_position=None, require_qsa=False, require_selector=False, require_raw=False, candidate=False, require_oracle=False, require_permutation=False, prefill_last_layer=8, selected_qsa_layer=None, allow_verifier_change=False):
    graph = compare(root, control, position, require_gdn=True, require_state=True, candidate=candidate or allow_verifier_change)
    arms = read_rows(root / "held-width3.json")
    schedule, _ = load_steps(root / "held-width3.log")
    results = []
    stock_baseline = read_rows(control / "held-width3.json")[0] if candidate else None
    stock_owner = None
    if stock_baseline is not None:
        reference, = [item for item in stock_baseline["outputs"] if item["case"] == "timestamp"]
        stock_owner = "ie004-" + reference["owner"]
    for rank in range(2):
        capture = root / "captures"
        stock = {}
        if candidate:
            for name in ("prefill-state", "selector-prefill", "selector-raw"):
                stock[name] = [row for row in read_rows(control / "captures" / f"ie024-{name}-rank{rank}.jsonl")
                               if exact_native_id(row["owner"], stock_owner)]
        prefill = read_rows(capture / f"ie024-prefill-state-rank{rank}.jsonl")
        verifier = read_rows(capture / f"ie024-graph-layer-rank{rank}.jsonl")
        activation_rows = (read_rows(capture / f"ie024-prefill-activations-rank{rank}.jsonl")
                           if require_activations else [])
        boundaries = (read_rows(capture / f"ie024-prefill-boundary-rank{rank}.jsonl")
                      if boundary_position is not None else [])
        qsa_layer = 7 if selected_qsa_layer is None else selected_qsa_layer
        qsa_file = "ie024-qsa-prefill" if selected_qsa_layer is None else "ie024-qsa-selected-prefill"
        qsa_rows = (read_rows(capture / f"{qsa_file}-rank{rank}.jsonl")
                    if require_qsa or selected_qsa_layer is not None else [])
        selected_rows = (read_rows(capture / f"ie024-selector-prefill-rank{rank}.jsonl")
                         if selected_qsa_layer is not None else [])
        selector_rows = (read_rows(capture / f"ie024-selector-prefill-rank{rank}.jsonl")
                         if require_selector else [])
        raw_rows = (read_rows(capture / f"ie024-selector-raw-rank{rank}.jsonl")
                    if require_raw else [])
        oracle_rows = (read_rows(capture / f"ie024-selector-oracle-rank{rank}.jsonl")
                       if require_oracle else [])
        baseline_oracle = None
        permutations = (read_rows(capture / f"ie024-selector-permutation-rank{rank}.jsonl")
                        if require_permutation else [])
        frozen_q_by_arm = {}
        baseline_raw = None
        baseline_selector = None
        baseline_qsa = None
        baseline_selected = None
        baseline_boundaries = None
        baseline_activations = None
        baseline = None
        baseline_operands = None
        for arm in arms:
            timestamp, = [row for row in arm["outputs"] if row["case"] == "timestamp"]
            owner = "ie004-" + timestamp["owner"]
            observed = [row for row in prefill if exact_native_id(row["owner"], owner)]
            before, = [row for row in observed if row["phase"] == "read"]
            after, = [row for row in observed if row["phase"] == "write"]
            consumed, = [row for row in verifier if exact_native_id(row["owner"], owner)]
            span = (timestamp["cached"], timestamp["window_start"] - 1)
            for row in (before, after):
                if (row["first"], row["last"]) != span or not row["initial"]:
                    raise ValueError("prefill state did not belong to the exact restored Timestamp span")
                require_sha(row["sha256"])
            if before["slot"] != after["slot"] or before["backend"] != after["backend"]:
                raise ValueError("prefill read/write backend or physical ownership changed")
            native_batch, = [frame for frame in schedule if any(
                exact_native_id(row["request"], owner) and row["before"] == span[0]
                and row["scheduled"] == span[1] - span[0] + 1 for row in frame
            )]
            if len(native_batch) != 2:
                raise ValueError("prefill did not expose both scheduled requests")
            fingerprints = (before["sha256"], after["sha256"], require_sha(consumed["gdn_entry"]["sha256"]))
            if baseline is None:
                baseline = fingerprints
            result = dict(
                rank=rank, label=arm["label"], timestamp_prefill=list(span), backend=before["backend"],
                scheduler_rows=[row["scheduled"] for row in native_batch],
                prefill_input_exact=fingerprints[0] == baseline[0],
                prefill_write_exact=fingerprints[1] == baseline[1],
                verifier_entry_exact=fingerprints[2] == baseline[2],
                write_matches_verifier_entry=fingerprints[1] == fingerprints[2],
                same_prefill_and_verifier_slot=after["slot"] == consumed["gdn_entry"]["slot"],
            )
            if require_operands:
                operands = before["operands"]
                if set(operands) != {"q", "k", "v", "g", "beta"}:
                    raise ValueError("prefill operand fingerprints are incomplete")
                for fingerprint in operands.values():
                    require_sha(fingerprint)
                if baseline_operands is None:
                    baseline_operands = operands
                result["operands_exact"] = {
                    name: fingerprint == baseline_operands[name] for name, fingerprint in operands.items()
                }
            if require_activations:
                records = [row for row in activation_rows if exact_native_id(row["owner"], owner)]
                stages = {row["stage"]: row for row in records}
                if len(records) != 3 or set(stages) != {"attention-input", "projected-qkvz", "projected-ba"}:
                    raise ValueError("prefill activation trace lacks the three unique expected stages")
                for stage in stages.values():
                    if stage["first"] != span[0] or len(stage["rows"]) != span[1] - span[0] + 1:
                        raise ValueError("prefill activation trace does not cover the full restored span")
                    for fingerprint in stage["rows"]:
                        require_sha(fingerprint)
                if baseline_activations is None:
                    baseline_activations = stages
                activation_result = {}
                for name, stage in stages.items():
                    different = [
                        span[0] + i for i, (left, right) in enumerate(
                            zip(baseline_activations[name]["rows"], stage["rows"], strict=True)
                        ) if left != right
                    ]
                    activation_result[name] = dict(different_rows=len(different),
                                                   first=different[0] if different else None,
                                                   positions=different)
                result["activations"] = activation_result
            if boundary_position is not None:
                panel = [((row["layer"], row["stage"]), require_sha(row["sha256"]))
                         for row in boundaries if exact_native_id(row["owner"], owner)
                         and row["position"] == boundary_position]
                expected = [(layer, stage) for layer in range(prefill_last_layer + 1)
                            for stage in ("input", "attention-input", "attention-output", "mlp-output")]
                if [key for key, _ in panel] != expected:
                    raise ValueError("prefill boundaries lack ordered decoder coverage")
                if baseline_boundaries is None:
                    baseline_boundaries = panel
                differences = [key for (key, fingerprint), (_, baseline_hash)
                               in zip(panel, baseline_boundaries, strict=True) if fingerprint != baseline_hash]
                result["boundary_trace"] = dict(position=boundary_position, compared=len(expected),
                                                first=differences[0] if differences else None,
                                                different=differences)
            if require_qsa or selected_qsa_layer is not None:
                panel = [(row["stage"], require_sha(row["sha256"]))
                         for row in qsa_rows if exact_native_id(row["owner"], owner)
                         and (row["layer"], row["position"]) == (qsa_layer, boundary_position)]
                expected = ["qkv", "selected", "query", "sparse-output", "projection-input"]
                if [name for name, _ in panel] != expected:
                    raise ValueError("QSA trace lacks exact ordered stage coverage")
                if baseline_qsa is None:
                    baseline_qsa = panel
                result["qsa_exact"] = {name: actual == baseline_hash
                                       for (name, actual), (_, baseline_hash)
                                       in zip(panel, baseline_qsa, strict=True)}
            if selected_qsa_layer is not None:
                selected, = [row for row in selected_rows
                             if exact_native_id(row["owner"], owner) and row["position"] == boundary_position]
                fields = {name: require_sha(value) for name, value in selected["fingerprints"].items()}
                if set(fields) != {"query", "key-bytes", "scores", "blocks", "selected"}:
                    raise ValueError("selected QSA trace lacks required selector fingerprints")
                if baseline_selected is None:
                    baseline_selected = fields
                result["selected_qsa_layer"] = selected_qsa_layer
                result["selected_qsa_exact"] = {name: value == baseline_selected[name]
                                                for name, value in fields.items()}
            if require_selector:
                selector, = [row for row in selector_rows
                             if exact_native_id(row["owner"], owner) and row["position"] == boundary_position]
                fingerprints = selector["fingerprints"]
                if set(fingerprints) != {"query", "key-bytes", "scores", "blocks", "selected"}:
                    raise ValueError("selector fingerprint coverage is incomplete")
                for value in fingerprints.values():
                    require_sha(value)
                if fingerprints["selected"] != dict(panel)["selected"]:
                    raise ValueError("selector expansion differs from QSA selection handoff")
                native_by_owner = {row["request"]: row for row in native_batch}
                worker_reads = [row for row in prefill
                                if row["phase"] == "read" and row["owner"] in native_by_owner]
                if len(worker_reads) != 2 or {row["owner"] for row in worker_reads} != native_by_owner.keys():
                    raise ValueError("missing worker-side packed prefill order")
                for row in worker_reads:
                    native = native_by_owner[row["owner"]]
                    if (row["first"], row["last"]) != (native["before"], native["before"] + native["scheduled"] - 1):
                        raise ValueError("worker prefill span differs from scheduler custody")
                slot = worker_reads.index(before)
                physical = boundary_position - span[0] + sum(
                    row["last"] - row["first"] + 1 for row in worker_reads[:slot]
                )
                if selector["physical_row"] != physical or selector["shapes"]["rows"] != sum(result["scheduler_rows"]):
                    raise ValueError("selector row is inconsistent with the worker's packed prefill order")
                if baseline_selector is None:
                    baseline_selector = selector
                if selector["visible"] != baseline_selector["visible"]:
                    raise ValueError("selector compared different logical visibility")
                result["selector"] = dict(
                    physical_row=physical, visible=selector["visible"], geometry=selector["shapes"],
                    exact={key: val == baseline_selector["fingerprints"][key]
                           for key, val in fingerprints.items()},
                )
            if require_raw:
                raw_panel = [(row["stage"], require_sha(row["sha256"])) for row in raw_rows
                             if exact_native_id(row["owner"], owner)
                             and (row["layer"], row["position"]) == (7, boundary_position)]
                if [name for name, _ in raw_panel] != ["input", "raw-q", "raw-k"]:
                    raise ValueError("raw selector projection is missing authenticated stages")
                if baseline_raw is None:
                    baseline_raw = raw_panel
                result["selector_raw_exact"] = {
                    name: value == baseline_value for (name, value), (_, baseline_value)
                    in zip(raw_panel, baseline_raw, strict=True)
                }
            if require_permutation:
                perm, = [row for row in permutations if exact_native_id(row["owner"], owner)]
                if (perm["position"], perm["native_row"], perm["packed_rows"], perm["clone_exact"]) != (
                    boundary_position, physical, selector["shapes"]["rows"], True
                ):
                    raise ValueError("row permutations lack packed projection custody")
                if [move["row"] for move in perm["moves"]] != [94, 108, 1502, 1516]:
                    raise ValueError("row permutation does not cover the four predeclared slots")
                raw_q = dict(raw_panel)["raw-q"]
                for move in perm["moves"]:
                    if (move["tile_offset"] != move["row"] % 64
                            or (move["q_different"] == 0) != (require_sha(move["q_sha256"]) == raw_q)):
                        raise ValueError("inconsistent stock Q row permutation comparison")
                frozen_q_by_arm[arm["label"]] = raw_q
                result["q_permutation"] = perm["moves"]
            if require_oracle:
                oracle, = [row for row in oracle_rows if exact_native_id(row["owner"], owner)]
                if (oracle["position"], oracle["physical_row"], oracle["packed_rows"]) != (
                    boundary_position, physical, selector["shapes"]["rows"]
                ):
                    raise ValueError("one-row oracle lacks native selector custody")
                fingerprints_oracle = oracle["fingerprints"]
                for pair in fingerprints_oracle.values():
                    if set(pair) != {"q", "k"}:
                        raise ValueError("one-row oracle lacks Q or K")
                    for value in pair.values():
                        require_sha(value)
                raw = dict(raw_panel)
                if fingerprints_oracle["stock_packed"] != {"q": raw["raw-q"], "k": raw["raw-k"]}:
                    raise ValueError("one-row oracle changed the captured packed stock reference")
                if baseline_oracle is None:
                    baseline_oracle = fingerprints_oracle["stock_packed"]
                result["q_oracle"] = dict(
                    q_matches_packed_baseline={name: row["q"] == baseline_oracle["q"]
                                               for name, row in fingerprints_oracle.items()},
                    k_matches_packed_baseline={name: row["k"] == baseline_oracle["k"]
                                               for name, row in fingerprints_oracle.items()},
                    q_elements_different_to_fp64=oracle["q_elements_different_to_fp64"],
                )
            if candidate:
                stock_selector, = stock["selector-prefill"]
                stock_state, = [row for row in stock["prefill-state"] if row["phase"] == "write"]
                stock_raw = {row["stage"]: row["sha256"] for row in stock["selector-raw"]}
                result["candidate_vs_stock_baseline"] = dict(
                    dispatched=selector["q_only_candidate"],
                    raw={name: value == stock_raw[name] for name, value in raw_panel},
                    selector={name: value == stock_selector["fingerprints"][name]
                              for name, value in fingerprints.items()},
                    state=after["sha256"] == stock_state["sha256"],
                    logits=graph["candidate_logits_exact_to_stock_baseline"][arm["label"]],
                )
            results.append(result)
        if require_permutation:
            if (frozen_q_by_arm["baseline"] != frozen_q_by_arm["swap"]
                    or frozen_q_by_arm["baseline"] == frozen_q_by_arm["later-peer"]):
                raise ValueError("stock packed Q split did not reproduce")
            for result in (row for row in results if row["rank"] == rank):
                for move in result["q_permutation"]:
                    move["matches_stock"] = [label for label, expected in frozen_q_by_arm.items()
                                             if move["q_sha256"] == expected]
    return dict(observer_exact=graph["observer_exact"], position=position, arms=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--position", type=int, required=True)
    parser.add_argument("--require-operands", action="store_true")
    parser.add_argument("--require-activations", action="store_true")
    parser.add_argument("--boundary-position", type=int)
    parser.add_argument("--prefill-last-layer", type=int, default=8)
    parser.add_argument("--require-qsa", action="store_true")
    parser.add_argument("--selected-qsa-layer", type=int)
    parser.add_argument("--require-selector", action="store_true")
    parser.add_argument("--require-raw", action="store_true")
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument("--allow-verifier-change", action="store_true")
    parser.add_argument("--require-oracle", action="store_true")
    parser.add_argument("--require-permutation", action="store_true")
    args = parser.parse_args()
    if args.require_permutation and (not args.require_raw or args.candidate):
        parser.error("--require-permutation requires --require-raw on the stock path")
    if args.require_oracle and (not args.require_raw or args.candidate):
        parser.error("--require-oracle requires --require-raw on the stock path")
    if args.candidate and not args.require_raw:
        parser.error("--candidate requires --require-raw and the traced stock control")
    if (args.require_qsa or args.require_selector or args.require_raw) and args.boundary_position != 10974:
        parser.error("--require-qsa requires --boundary-position 10974")
    if args.selected_qsa_layer is not None and (
        args.selected_qsa_layer < 0 or args.boundary_position is None
        or args.require_qsa or args.require_selector or args.require_raw
    ):
        parser.error("--selected-qsa-layer requires a boundary position and a separate selected trace")
    print(json.dumps(assess(args.run, args.control, args.position, require_operands=args.require_operands or args.require_activations,
                            require_activations=args.require_activations, boundary_position=args.boundary_position,
                            require_qsa=args.require_qsa or args.require_selector or args.require_raw,
                            require_selector=args.require_selector or args.require_raw,
                            require_raw=args.require_raw, candidate=args.candidate, require_oracle=args.require_oracle, require_permutation=args.require_permutation, prefill_last_layer=args.prefill_last_layer,
                            selected_qsa_layer=args.selected_qsa_layer,
                            allow_verifier_change=args.allow_verifier_change), indent=2))
