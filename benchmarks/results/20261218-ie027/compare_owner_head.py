"""Compare native grouped head and owner split on the same ordered witness."""
from pathlib import Path
import json
import sys
from summarize_order import summarize, panel


def first(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                None if len(a) == len(b) else min(len(a), len(b)))


def report(root):
    data = summarize(root)
    base = root / "parameter"
    data["peer_second"] = []
    for a, b in zip(panel(base, "peeronly", "peer"), panel(base, "second", "peer"), strict=True):
        data["peer_second"].append(dict(
            first_token=first(a["token_ids"], b["token_ids"]),
            first_score=first(a["logprobs"]["top_logprobs"], b["logprobs"]["top_logprobs"])))
    data["short"] = {}
    for c in (1, 2):
        for trial in ("warm", "measured", "second", "third"):
            key = f"c{c}-{trial}"
            wave = json.loads((base / (key + ".json")).read_text())
            if (wave["submitted"], wave["completed"], wave["input_tokens"],
                    wave["output_tokens"]) != (c, c, 2048, 128):
                raise ValueError("unexpected wave geometry")
            if wave["sampling_errors"] or wave["server_metric_error"]:
                raise ValueError("missing wave telemetry")
            data["short"][key] = {k: wave[k] for k in (
                "aggregate_output_tps", "median_request_decode_tps", "median_ttft_s",
                "peak_active", "peak_queued", "seconds_by_open_stream_count")}
    return data


if __name__ == "__main__":
    print(json.dumps([report(Path(arg)) for arg in sys.argv[1:]], indent=2))
