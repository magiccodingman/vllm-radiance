"""Summarize live order, tool and shared-clock waves without copying prompts."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from summarize_order import assess


def replay_digest(folder):
    """Ignore random IDs and timing, retain exact generated function strings."""
    responses = []
    for attempt in range(1, 31):
        response = json.loads((folder / "raw" / f"{attempt:03}.json").read_text())
        choice, = response["choices"]
        message = choice["message"]
        responses.append([message.get("reasoning"), message.get("content"),
                          [t["function"] for t in message["tool_calls"]],
                          choice["finish_reason"], response["usage"]["completion_tokens"]])
    encoded = json.dumps(responses, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def summarize(root, prior):
    d = root / "parameter"
    report = assess(root)
    report["tool"] = json.loads((d / "tool/summary.json").read_text())
    report["request_sha256"] = sha256((d / "tool/request.json").read_bytes()).hexdigest()
    baseline = prior / "parameter/tool"
    if sha256((baseline / "request.json").read_bytes()).hexdigest() != report["request_sha256"]:
        raise ValueError("different sampled requests")
    report["sampled_sequences"] = {prior.resolve().name: replay_digest(baseline),
                                    root.resolve().name: replay_digest(d / "tool")}
    rows = list(map(json.loads, (d / "tool/results.jsonl").read_text().splitlines()))
    if ([row["attempt"] for row in rows] != list(range(1, 31))
            or report["tool"]["attempts"] != 30
            or sum(row["pass"] for row in rows) != report["tool"]["passes"]):
        raise ValueError("incomplete sampled tool evidence")
    report["misses"] = [[row["attempt"], row.get("name")] for row in rows if not row["pass"]]
    for gate in ("client-tool", "open-object"):
        path, = d.glob(gate + "/*/summary.json")
        data = json.loads(path.read_text())
        report[gate] = {k: data[k] for k in ("requests", "passed", "failed")}
        if data["requests"] != 40 or data["passed"] + data["failed"] != 40:
            raise ValueError("incomplete " + gate)
    report["waves"] = {}
    for c in (1, 2):
        for trial in ("warm", "measured", "second", "third"):
            key = f"c{c}-{trial}"
            w = json.loads((d / (key + ".json")).read_text())
            if (w["schema"], w["submitted"], w["completed"], w["input_tokens"],
                    w["output_tokens"]) != (2, c, c, 2048, 128):
                raise ValueError("unexpected geometry")
            if w["sampling_errors"] or w["server_metric_error"]:
                raise ValueError("incomplete telemetry")
            result = {k: w[k] for k in ("aggregate_output_tps", "median_request_decode_tps",
                      "median_ttft_s", "peak_active", "peak_queued", "seconds_by_open_stream_count")}
            for name in ("spec_decode_num_draft_tokens_total", "spec_decode_num_accepted_tokens_total",
                         "num_preemptions_total", "prompt_tokens_cached_total"):
                value, = [v for k, v in w["server_metric_deltas"].items() if k.split("{")[0] == name]
                result[name] = value
            report["waves"][key] = result
    report["failures"] = sorted(p.name for p in d.glob("*-failure"))
    return report


if __name__ == "__main__":
    print(json.dumps(summarize(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
