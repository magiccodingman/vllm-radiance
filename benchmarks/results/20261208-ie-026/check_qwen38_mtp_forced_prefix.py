"""Reproduce the historical mismatch and force its shared prefix in each mode."""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

from qwen38_mtp_wire_capture import BASE, FIXTURES, complete, digest, metric_counts


def post(route, data):
    request = Request(BASE + route, data=json.dumps(data).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def completion(prompt, width, request_id=None):
    payload = dict(model="qwen38-ie026", prompt=prompt, temperature=0,
               seed=17, max_tokens=width, ignore_eos=True, return_token_ids=True,
               return_tokens_as_token_ids=True, logprobs=5)
    if request_id is not None:
        payload["request_id"] = request_id
    obj = post("/v1/completions", payload)
    choice, = obj["choices"]
    score = choice["logprobs"]
    if (len(choice["token_ids"]) != width or choice["finish_reason"] != "length"
            or len(score["top_logprobs"]) != width or len(score["token_logprobs"]) != width):
        raise ValueError("forced completion did not return aligned IDs and scores")
    return {"ids": choice["token_ids"], "scores": score["top_logprobs"]}


def metric_delta(before, after):
    return {key: after[key] - value for key, value in before.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("control", "mtp"))
    p.add_argument("output", type=Path)
    p.add_argument("archived", type=Path)
    args = p.parse_args()
    prompt = FIXTURES[0]
    key = digest(prompt)
    archives = {mode: json.loads((args.archived / f"{mode}.private.json").read_text())[key]["initial"]
                for mode in ("control", "mtp")}
    left, right = (archives[m]["ids"] for m in ("control", "mtp"))
    pos = next(i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b)
    if pos != 13:
        raise ValueError("archived first divergence moved")
    before = metric_counts()
    _, trace = complete(prompt)
    if trace != archives[args.mode]:
        raise ValueError("natural token or score stream differs from the matching historical arm")
    after_natural = metric_counts()
    prompt_ids = post("/tokenize", {"model": "qwen38-ie026", "prompt": prompt,
                                    "add_special_tokens": False})["tokens"]
    token_baseline = completion(prompt_ids, 8)
    if token_baseline["ids"] != trace["ids"][:8]:
        raise ValueError("token-ID prompt did not reproduce the natural prefix")
    outcomes = {}
    for offset, width in ((12, 2), (13, 1), (13, 4), (14, 1)):
        prefix = prompt_ids + trace["ids"][:offset]
        one, two = completion(prefix, width), completion(prefix, width)
        if one != two:
            raise ValueError("forced replay differed within one arm")
        outcomes[f"{offset}/{width}"] = {
            "prompt_digest": digest(prefix),
            "ids_sha256": digest(one["ids"]),
            "scores_sha256": digest(one["scores"]),
            "first_matches_archived_target": one["ids"][0] == left[offset],
            "first_matches_archived_mtp": one["ids"][0] == right[offset],
        }
    data = {"mode": args.mode, "fixture_digest": key, "natural_exact": True,
            "token_prompt_prefix_exact": True, "first_difference_index": pos,
            "natural_metrics": metric_delta(before, after_natural),
            "forced_metrics": metric_delta(after_natural, metric_counts()), "forced": outcomes}
    with args.output.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
