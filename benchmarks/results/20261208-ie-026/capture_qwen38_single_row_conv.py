"""Collect the marked candidate wire without requiring stock numerical identity."""
import argparse
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

from original import BASE, FIXTURES, complete, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("control",))
    p.add_argument("output", type=Path)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    prompt = FIXTURES[0]
    payload = dict(model="qwen38-ie026", prompt=prompt, temperature=0, seed=17,
                   max_tokens=48, ignore_eos=True, return_token_ids=True,
                   return_tokens_as_token_ids=True, logprobs=5,
                   request_id="ie026-native-verifier")
    req = Request(BASE + "/v1/completions", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as response:
        row, = json.load(response)["choices"]
    logs = row["logprobs"]
    actual = dict(ids=row["token_ids"], top=logs["top_logprobs"], chosen=logs["token_logprobs"])
    if row["finish_reason"] != "length" or any(len(x) != 48 for x in actual.values()):
        raise ValueError("candidate returned an incomplete aligned wire")
    record = {"fixture_digest": digest(prompt), "candidate_sha256": digest(actual), "archive": {}}
    for mode in ("control", "mtp"):
        expected = json.loads((args.archive / f"{mode}.private.json").read_text())[digest(prompt)]["initial"]
        pairs = list(zip(actual["ids"], expected["ids"], strict=True))
        record["archive"][mode] = {
            "first_difference": next((i for i, (a, b) in enumerate(pairs) if a != b), None),
            "token_agreement": sum(a == b for a, b in pairs),
            "wire_exact": actual == expected,
        }
    if os.getenv("RADIANCE_IE026_VERIFY_UNMARKED") == "1":
        _, stock = complete(prompt)
        expected = json.loads((args.archive / "control.private.json").read_text())[digest(prompt)]["initial"]
        if stock != expected:
            raise ValueError("unmarked same-prompt stock wire changed")
        record["unmarked_stock_exact"] = True
    fd = os.open(args.output.with_suffix(".private.json"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as out:
        json.dump(actual, out)
    with args.output.open("x") as out:
        json.dump(record, out, indent=2)


if __name__ == "__main__":
    main()
