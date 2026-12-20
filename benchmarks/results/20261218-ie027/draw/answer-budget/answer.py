"""Replay first measured reasoning-only length finish per category from a standard journal."""
import hashlib
import json
import random
import sys
from pathlib import Path

from betterbench import client
from betterbench.config import Config
from betterbench.corpus import load_corpus, nonce, with_nonce


def digest(data):
    return hashlib.sha256(data).hexdigest()


def cases(root):
    rng = random.Random(1234)
    config = Config.load("standard.json")
    index = 0
    for cat, prompts in load_corpus("../betterbench-pinned/corpus/v1").items():
        found = False
        for i in list(range(config.warmup)) + list(range(config.runs_per_category)):
            index += 1
            prompt = prompts[i % len(prompts)]
            messages = with_nonce(prompt.messages, nonce(rng))
            row = json.loads((root / f"request-{index:06d}.json").read_text())["record"]
            assert row["prompt_id"] == prompt.id and row["category"] == cat
            assert digest(json.dumps(messages, sort_keys=True, allow_nan=False).encode()) == row["messages_sha256"]
            if (index - 1) % (config.warmup + config.runs_per_category) < config.warmup or found:
                continue
            if row["finish_reason"] == "length" and set(row["text_sha256"]) == {"reasoning"}:
                assert row["completion_tokens"] == prompt.max_tokens < 2048
                found = True
                yield index, messages, row, config
        assert found, cat


def run(index, messages, row, cfg):
    original = client._delta_text
    channels = {"content": bytearray(), "reasoning": bytearray()}

    def capture(delta):
        for k, buf in channels.items():
            buf.extend((delta.get(k) or "").encode())
        return original(delta)

    client._delta_text = capture
    try:
        result = client.stream_chat_sync("http://127.0.0.1:18746/v1", "qwen4-amd-mxfp4-smoke",
            messages, max_tokens=2048, temperature=cfg.effective_temp(), top_p=cfg.top_p,
            top_k=cfg.top_k, seed=cfg.seed, timeout=cfg.timeout_s)
    finally:
        client._delta_text = original
    assert result.ok and result.prompt_tokens == row["prompt_tokens"]
    prefix = hashlib.sha256()
    match = None
    for n, byte in enumerate(channels["reasoning"], 1):
        prefix.update(bytes([byte]))
        if prefix.hexdigest() == row["text_sha256"]["reasoning"]:
            match = n
            break
    return dict(index=index, category=row["category"], original_cap=row["completion_tokens"],
                matched_prefix_bytes=match, finish=result.finish_reason, tokens=result.completion_tokens,
                answer_bytes=len(channels["content"].strip()), hashes={k: digest(v) for k,v in channels.items()})


if __name__ == "__main__":
    panel = list(cases(Path(sys.argv[1])))
    assert len(panel) == 8
    for case in panel:
        print(json.dumps(run(*case)) if sys.argv[2] == "run" else case[0], flush=True)
