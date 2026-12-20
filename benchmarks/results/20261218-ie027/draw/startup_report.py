"""Offline companion to the pinned R102 smoke. No model calls or restart actions."""
import argparse
import json
from pathlib import Path

from startup_signal import COUNTS, observe


def report(directory):
    signal = observe(directory)
    # Subsequent windows may include concurrent traffic or constrained decoding.
    for key in ("rounds", "ms_per_round"):
        signal.pop(key, None)
    rows = [json.loads(line) for line in (directory / "stages.jsonl").read_text().splitlines()]
    if [r["stage"] for r in rows] != ["models", "chat", "reasoning", "tool", "stream"]:
        raise ValueError("Expected one ordered smoke run")
    models, chat, reasoning, tool, stream = (r["result"] for r in rows)
    if not any(m["id"] == "qwen4-dev" and m["max_model_len"] == 131072 for m in models["data"]):
        raise ValueError("Unexpected served profile")
    for key, metric in (("prompt_tokens", "prompt_tokens_total"),
                        ("completion_tokens", "generation_tokens_total")):
        counts = [r["result"]["usage"][key] for r in rows[1:]]
        if any(type(v) is not int or v <= 0 for v in counts) or sum(counts) != COUNTS[metric]:
            raise ValueError("Unexpected smoke token accounting")
    answer, = chat["choices"]
    thought, = reasoning["choices"]
    action, = tool["choices"]
    call, = action["message"]["tool_calls"]
    function = call["function"]
    if (answer["finish_reason"] != "stop" or "tokyo" not in answer["message"]["content"].casefold()
            or not thought["message"].get("reasoning") or thought["finish_reason"] not in ("length", "stop")
            or action["finish_reason"] != "tool_calls" or function["name"] != "lookup_city"
            or json.loads(function["arguments"])["city"].casefold() != "tokyo"
            or stream["usage"]["completion_tokens"] != 64 or not stream["last_s"] > stream["first_s"]):
        raise ValueError("Smoke response mismatch")
    signal["reasoning_finish"] = thought["finish_reason"]
    signal["reasoning_answer_graded"] = False
    return signal


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="+")
    print(json.dumps([report(d) for d in parser.parse_args().directory], indent=2))
