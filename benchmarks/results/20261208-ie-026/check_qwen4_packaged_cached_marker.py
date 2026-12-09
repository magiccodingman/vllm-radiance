"""Compare unmarked and marked single-row continuation after device prefix reuse."""
import json
from pathlib import Path
import sys
from uuid import uuid4

from check_gdn_prefix_resume_live import PROMPTS, tokenize_fixture
from check_qwen4_packaged_natural import MODEL, digest, request


PREFIX = 4352
OUTPUT_TOKENS = 16
WIRE = ("token_ids", "text", "finish_reason", "logprobs")


def post(path, body):
    with request(path, {"model": MODEL, **body}) as response:
        return json.load(response)


def completion(prompt, salt, output_tokens, marker=None):
    payload = dict(prompt=prompt, cache_salt=salt, temperature=0, seed=17,
                   max_tokens=output_tokens, ignore_eos=True, return_token_ids=True, logprobs=5)
    if marker:
        payload["request_id"] = f"ie026-mhm-cert-{marker}"
    result = post("/v1/completions", payload)
    choice, = result["choices"]
    usage = result["usage"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if usage["prompt_tokens"] != len(prompt) or len(choice["token_ids"]) != output_tokens:
        raise ValueError("Unexpected cache probe request geometry")
    return dict(cached=cached, **{field: choice[field] for field in WIRE})


def probe(sentence, marker):
    prompt = tokenize_fixture(post, sentence, PREFIX + 2)
    cold = completion(prompt[:-1], uuid4().hex, OUTPUT_TOKENS)
    cached = {}
    for arm in ("stock", "marked"):
        salt = uuid4().hex
        primer = completion(prompt, salt, 1)
        if primer["cached"] != 0:
            raise ValueError("Cache probe primer was not isolated")
        cached[arm] = completion(prompt[:-1], salt, OUTPUT_TOKENS,
                                 marker if arm == "marked" else None)
    if cold["cached"] != 0 or any(row["cached"] != PREFIX for row in cached.values()):
        raise ValueError("Required single-row cached continuation was not observed")
    return dict(marker=marker, prompt_sha256=digest(prompt[:-1]), prompt_tokens=PREFIX + 1,
                arms={arm: dict(cached=row["cached"], wire_sha256=digest([row[k] for k in WIRE]))
                      for arm, row in {"cold": cold, **cached}.items()},
                marked_equals_stock={k: cached["marked"][k] == cached["stock"][k] for k in WIRE},
                resumed_equals_cold={k: cached["stock"][k] == cold[k] for k in WIRE})


def main(root):
    cases = [probe(sentence, i) for i, sentence in enumerate(PROMPTS, 1201)]
    with (root / "cached-marker.json").open("x") as out:
        json.dump(cases, out, indent=2)
        out.write("\n")
    if not all(all(case["marked_equals_stock"].values()) for case in cases):
        raise SystemExit("Marked cache continuation differed from its unmarked control")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
