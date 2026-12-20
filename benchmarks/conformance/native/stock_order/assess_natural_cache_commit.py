"""Join natural cache receipts to committed sampler rows at a focal position."""
import argparse
import json
from pathlib import Path

from assess_graph_hostkv import read_waves
from assess_graph_norm_dispatch import read_rows
from qwen_r9700_lab.diagnostic_contract import digest
from qwen_r9700_lab.natural_telemetry import (
    committed_position_row,
    load_steps,
    request_telemetry,
)


def assess(root, log, baseline_root, position, generated_index):
    waves = read_waves(root)
    baseline_waves = {(wave["repeat"], wave["arm"]): wave for wave in read_waves(baseline_root)}
    if len(waves) != 8 or {(wave["repeat"], wave["arm"]) for wave in waves} != baseline_waves.keys():
        raise ValueError("incomplete natural cache wave coverage")
    capture = root / "captures"
    frames = read_rows(capture / "ie023-natural-rank0.jsonl")
    if frames != read_rows(capture / "ie023-natural-rank1.jsonl"):
        raise ValueError("natural ownership differs between ranks")
    schedule, verifier = load_steps(log)
    reports = []
    for wave in waves:
        key, focal = wave["outputs"]
        names = {key["request_id"]: "key", focal["request_id"]: "timestamp"}
        trace = request_telemetry(focal["request_id"], key["request_id"], schedule, verifier)
        row, offset = committed_position_row(trace["verifier_rows"], position)
        token = focal["ids"][generated_index]
        if row["sampled_ids"][offset] != token:
            raise ValueError("native commit differs from the API receipt")
        matches = [frame for frame in frames if any(
            names.get(owner) == "timestamp" and token_position == position
            for owner, _, token_position, *_ in frame["rows"]
        )]
        selected = [frame for frame in matches if any(
            names.get(owner) == "timestamp" and token_position == row["positions"][0]
            for owner, _, token_position, *_ in frame["rows"]
        )]
        frame, = selected
        slots = [[names[owner], physical, token_position]
                 for owner, physical, token_position, *_ in frame["rows"]]
        key_positions = [pos for case, _, pos in slots if case == "key"]
        key_trace = request_telemetry(key["request_id"], focal["request_id"], schedule, verifier)
        peer, = [record for record in key_trace["verifier_rows"]
                 if record["positions"] == key_positions and record["slot"] != row["slot"]]
        if peer["requests"] != row["requests"] or peer["batch_draft_count"] != row["batch_draft_count"]:
            raise ValueError("focal and peer verifier batch metadata disagree")
        baseline = baseline_waves[wave["repeat"], wave["arm"]]["outputs"][1]
        scores = row["raw_top_scores"][offset]
        reports.append(dict(
            repeat=wave["repeat"], arm=wave["arm"], graph_mode=frame["graph_mode"],
            batch=frame["batch"], slots=slots, focal_slot=row["slot"], focal_offset=offset,
            batch_drafts=row["batch_draft_count"], accepted_drafts=row["accepted_draft_count"],
            rejected_drafts=row["rejected_draft_count"], focal_inputs_sha256=digest(row["input_ids"]),
            causal_inputs_sha256=digest(row["input_ids"][:offset + 1]),
            peer_inputs_sha256=digest(peer["input_ids"]),
            peer_accepted_drafts=peer["accepted_draft_count"],
            raw_first_token_committed=row["raw_top_ids"][offset][0] == token,
            raw_top_two_gap=scores[0] - scores[1],
            original_prefix_exact=focal["ids"][:generated_index] == baseline["ids"][:generated_index],
            original_focal_token_exact=token == baseline["ids"][generated_index],
        ))
    return dict(position=position, generated_index=generated_index, waves=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "log", "baseline"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--position", type=int, required=True)
    parser.add_argument("--generated-index", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.log, args.baseline, args.position, args.generated_index), indent=2))
