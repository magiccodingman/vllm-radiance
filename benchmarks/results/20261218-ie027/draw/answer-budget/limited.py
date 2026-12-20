"""Compare short-cap chat completion with a native thinking budget."""
import hashlib
import json
from pathlib import Path
import sys

from answer import cases, client


def measure(case, limited):
    index, messages, row, cfg = case
    channels = {k: bytearray() for k in ("reasoning", "reasoning_content", "content")}
    original = client._delta_text

    def capture(delta):
        for key, buf in channels.items():
            buf.extend((delta.get(key) or "").encode())
        return original(delta)

    client._delta_text = capture
    try:
        result = client.stream_chat_sync(
            "http://127.0.0.1:18746/v1", "qwen4-amd-mxfp4-smoke", messages,
            max_tokens=row["completion_tokens"], temperature=cfg.effective_temp(),
            top_p=cfg.top_p, top_k=cfg.top_k, seed=cfg.seed, timeout=cfg.timeout_s,
            extra_body={"thinking_token_budget": row["completion_tokens"] // 4} if limited else None)
    finally:
        client._delta_text = original
    if not result.ok:
        raise RuntimeError("request failed")
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in channels.items() if v}
    if not limited and (hashes != row["text_sha256"] or result.finish_reason != row["finish_reason"]
                    or result.prompt_tokens != row["prompt_tokens"]
                    or result.completion_tokens != row["completion_tokens"]):
        raise ValueError(f"control changed at {index}")
    return dict(index=index, category=row["category"], budget=row["completion_tokens"] // 4 if limited else None, hashes=hashes,
                cap=row["completion_tokens"], tokens=result.completion_tokens,
                prompt_tokens=result.prompt_tokens, finish=result.finish_reason,
                content_bytes=len(channels["content"].strip()),
                reasoning_bytes=sum(len(channels[k]) for k in ("reasoning", "reasoning_content")))


if __name__ == "__main__":
    panel = list(cases(Path(sys.argv[1])))
    if len(panel) != 8 or not __debug__:
        raise ValueError("expected eight checked cases")
    for limited in (False, True):
        for case in panel:
            print(json.dumps(measure(case, limited)) if sys.argv[2] == "run" else case[0], flush=True)
