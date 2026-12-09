"""Replay the retained Flash-Next request sequence without publishing raw data."""

import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen


FIXTURES = {
    "sequence-0-512.json": (
        "ab23e1ffb19fb3182155187c777abb75cdd595107bb143b4850bd6cedc6f0b9b",
        "completions",
        ("token_ids", "text", "finish_reason", "stop_reason"),
    ),
    "sequence-1-json.json": (
        "5e1baa80dc3cf0dee6f66b101bd53a6438fea8045dba124277f9d31d4b521715",
        "chat/completions",
        ("message", "finish_reason", "stop_reason"),
    ),
    "sequence-n9-continuous.json": (
        "a25b6cabcc06ed77c6e007a9f4324cffa1edfab51721221e97eb77b9668d908f",
        "completions",
        ("token_ids", "text", "finish_reason", "stop_reason", "logprobs"),
    ),
}


def read_fixtures(directory):
    for filename, (expected, route, fields) in FIXTURES.items():
        content = (directory / filename).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"fixture digest mismatch: {filename}")
        raw = json.loads(content)
        body = raw["body"]
        if isinstance(body, str):
            body = json.loads(body)
        reference, = body["choices"]
        if raw["status"] != 200 or any(field not in reference for field in fields):
            raise ValueError(f"incomplete original wire: {filename}")
        yield filename, route, fields, raw["payload"], reference


def run_holdouts(directory):
    requests = (
        ("completion", "completions", dict(
            prompt="In C#, an interface and an abstract class differ because",
            return_token_ids=True, ignore_eos=True, max_tokens=12,
        )),
        ("structured_chat", "chat/completions", dict(
            messages=[{"role": "user", "content":
                       'Answer only JSON with a boolean "is_even": is 24 even?'}],
            response_format={"type":"json_schema","json_schema":{
                "name":"parity","strict":True,"schema":{
                    "type":"object","properties":{"is_even":{"type":"boolean"}},
                    "required":["is_even"],"additionalProperties":False,
                },
            }},
            max_tokens=32,
        )),
    )
    passing = True
    for name, route, fields in requests:
        payload = dict(model="flash-next-v2-giant", temperature=0, seed=17, **fields)
        response = []
        for _ in range(2):
            request = Request(f"http://127.0.0.1:18746/v1/{route}",
                              data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=120) as wire:
                choice, = json.load(wire)["choices"]
            response.append(choice)
        a, b = response
        if name == "completion":
            seen = a.get("token_ids")
            satisfied = isinstance(seen, list) and len(seen) == 12 and a["finish_reason"] == "length"
            keys = ("token_ids", "text", "finish_reason", "stop_reason")
        else:
            keys = ("message", "finish_reason", "stop_reason")
            try:
                value = json.loads(a["message"]["content"])
                satisfied = value == {"is_even": True} and value["is_even"] is True
            except (KeyError, TypeError, ValueError):
                satisfied = False
        repeat_exact = all(key in a and key in b and a[key] == b[key] for key in keys)
        record = dict(case=name, repeat_exact=repeat_exact, behavioral_gate=satisfied,
                      response_sha256=hashlib.sha256(json.dumps({key:a.get(key) for key in keys},
                                                               sort_keys=True).encode()).hexdigest())
        with (directory / "flash-next-fresh-holdouts.jsonl").open("a") as output:
            output.write(json.dumps(record)+"\n")
        passing = passing and repeat_exact and satisfied
    return passing


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate fixtures without sending requests")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parents[1]
    fixtures = list(read_fixtures(directory / "witness"))
    if args.check:
        print(f"Authenticated {len(fixtures)} fixtures")
        return
    results = []
    for name, route, fields, payload, reference in fixtures:
        request = Request(
            f"http://127.0.0.1:18746/v1/{route}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=240) as response:
            actual, = json.load(response)["choices"]
        matches = {field: field in actual and actual[field] == reference[field] for field in fields}
        required = tuple(field for field in fields if field != "logprobs")
        results.append(
            {"fixture": name, "equal": matches, "wire_passed": all(matches[field] for field in required)}
        )
        with (directory / "flash-next-wires.jsonl").open("a") as receipt:
            receipt.write(json.dumps(results[-1]) + "\n")
    print(json.dumps(results))
    historical_pass = all(row["wire_passed"] for row in results)
    raise SystemExit(0 if historical_pass and run_holdouts(directory) else 1)


if __name__ == "__main__":
    main()
