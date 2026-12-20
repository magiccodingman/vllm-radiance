"""Bind native sampler score rows to frozen marked Qwen3.8 model and API outputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch


def read(path):
    return json.loads(path.read_bytes())


def native_rows(run, mode, rank):
    capture = run / "capture" / mode
    native = {}
    for line in (capture / f"rank{rank}.jsonl").read_text().splitlines():
        trace = json.loads(line)
        step = trace["step"]
        captured = torch.load(capture / f"sample-step{step}-rank{rank}.pt",
                              map_location="cpu", weights_only=True)
        rows = trace["rows"]
        if (captured["rank"], captured["step"]) != (rank, step):
            raise ValueError("sampler capture ownership differs")
        hashes = [sha256(row.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                  for row in captured["raw"]]
        if [row["logits_sha256"] for row in rows] != hashes or captured["raw_digests"] != hashes:
            raise ValueError("raw sampler rows differ from model trace")
        target, bonus = captured["target"], captured["bonus"]
        if target or bonus:
            if target != list(range(len(rows) - 1)) or bonus != [len(rows) - 1]:
                raise ValueError("unexpected single-request accepted gather order")
        elif len(rows) != 1:
            raise ValueError("ordinary sampler does not own exactly one row")
        raw, score_ids, scores = (captured[key] for key in ("raw", "score_ids", "scores"))
        sampled = captured["sampled"].flatten().tolist()
        for index, (row, token) in enumerate(zip(rows, sampled, strict=True)):
            if token < 0:
                continue
            if int(score_ids[index, 0]) != token:
                raise ValueError("score row did not belong to sampled token")
            position = row["position"]
            if position in native:
                raise ValueError("sampler output overlapped a committed position")
            native[position] = (row, raw[index], score_ids[index], scores[index], token)
    required = range(11, 15)
    if not all(position in native for position in required):
        raise ValueError("missing committed sampler row")
    return {position: native[position] for position in required}


def grade(run, frozen):
    if ((run / "exit-status.txt").read_text().strip() != "0"
            or (run / "watchdog-stop").exists()):
        raise ValueError("bounded diagnostic did not exit cleanly")
    stream = read(run / "restored-stream.json")
    if not (stream["done"] and stream["finish_events"] == 1 and stream["content_chunks"] > 0):
        raise ValueError("endpoint smoke did not restore")
    arm_rows = {}
    frozen_trace_count = 0
    for mode in ("control", "mtp"):
        name = f"{mode}.json"
        if (run / name).read_bytes() != (frozen / name).read_bytes():
            raise ValueError("frozen wire or counters changed")
        path = frozen / "capture" / mode
        for source in sorted(path.glob("*rank*.jsonl")):
            if source.read_bytes() != (run / "capture" / mode / source.name).read_bytes():
                raise ValueError(f"frozen rank trace changed: {source.name}")
            frozen_trace_count += 1
        arm_rows[mode] = [native_rows(run, mode, rank) for rank in (0, 1)]

    api = {mode: read(run / f"{mode}.marked.private.json") for mode in arm_rows}
    archive = read(frozen / "gate/qwen38-holdout-score-rows.json")
    (ordinary_serial,) = (arm for arm in archive["arms"] if arm["mode"] == "control")
    ordinary_scores = ordinary_serial["cases"]["1/4"]["score_rows"]
    if len(ordinary_scores) != 4:
        raise ValueError("ordinary serial archive has incomplete scored wire")
    output = []
    for index, pos in enumerate(range(11, 15)):
        modes = {}
        for mode in arm_rows:
            row, raw, ids, scores, token = arm_rows[mode][0][pos]
            second = arm_rows[mode][1][pos]
            if not (row["logits_sha256"] == second[0]["logits_sha256"]
                    and ids.equal(second[2]) and scores.equal(second[3]) and token == second[4]):
                raise ValueError("ranks disagree on mapped sampler contents")
            if api[mode]["ids"][index] != token:
                raise ValueError("API token does not match sampled row")
            emitted = {int(key.removeprefix("token_id:")): value
                       for key, value in api[mode]["scores"][index].items()}
            retained = dict(zip(ids.tolist(), scores.tolist(), strict=True))
            if emitted != retained:
                raise ValueError("API score values do not match sampler values")
            exact = raw.double().log_softmax(dim=-1)
            modes[mode] = (row, emitted, max(abs(value - float(exact[key]))
                                          for key, value in emitted.items()))
        serial, verifier = modes["control"], modes["mtp"]
        common = serial[1].keys() & verifier[1].keys()
        output.append({
            "context_position": pos,
            "conditioning_token_exact": serial[0]["token"] == verifier[0]["token"],
            "raw_logits_exact": serial[0]["logits_sha256"] == verifier[0]["logits_sha256"],
            "api_equals_native_sampler_on_both_arms": True,
            "api_top_scores_exact": serial[1] == verifier[1],
            "ordinary_serial_score_exact": {
                mode: sha256(json.dumps(api[mode]["scores"][index], separators=(",", ":"))
                             .encode()).hexdigest() == ordinary_scores[index]
                for mode in modes
            },
            "common_score_tokens": len(common),
            "max_common_score_difference": max(
                (abs(serial[1][key] - verifier[1][key]) for key in common), default=None,
            ),
            "max_absolute_error_from_local_fp64_logsoftmax": {
                mode: item[2] for mode, item in modes.items()
            },
        })
    if not all(row["conditioning_token_exact"] for row in output):
        raise ValueError("native scores compare different accepted histories")
    return {"run": run.name, "reference": frozen.name, "frozen_trace_count": frozen_trace_count,
            "restored_stream": stream, "matched_outputs": output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("run", "frozen"):
        parser.add_argument(path, type=Path)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
