"""Measure retrieval and exact structured output with confusable C# constants."""
import argparse
import hashlib
import json
import time
from urllib.request import Request, urlopen

def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="Server root URL, without /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=("plain", "json", "both"), default="both")
    parser.add_argument("--length", type=int, nargs="+", choices=(8192, 32512, 65024, 130048))
    return parser.parse_args()

def main():
    args = arguments()

    def post(path, body):
        data = json.dumps({"model": args.model, **body}).encode()
        request = Request(args.base_url.rstrip("/") + path, data=data, headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=180) as response:
            return json.load(response)

    def tokenize(text):
        return post("/tokenize", {"prompt": text, "add_special_tokens": False})["tokens"]

    filler = []
    for page in range(12):
        content = "\n".join(
            f"internal readonly record struct Item{page}_{i}(Guid Identifier, int Count, bool IsReady);"
            for i in range(950)
        )
        filler.extend(tokenize(content + "\n"))
        if len(filler) >= 130048:
            break
    assert len(filler) >= 130048

    start = tokenize("Find the requested verification code in the configuration records below.\n")
    schema = {"type": "object", "properties": {"code": {"type": "string", "pattern": "^[A-Z]{6,12}-[0-9]{5}$"}},
              "required": ["code"], "additionalProperties": False}
    cases = [(8192, 0.21, "ANCHOR-38172"), (32512, 0.54, "SAPPHIRE-73915"),
             (65024, 0.73, "LANTERN-16284"), (130048, 0.42, "ORCHARD-24687")]
    all_passed = True
    for length, fraction, expected in cases:
        if args.length and length not in args.length:
            continue
        offset = int(length * fraction)
        needle = tokenize(
            '\ninternal const string PreviewPaymentsVerificationCode = "GARNET-02467";\n'
            f'internal const string ReceivePaymentsVerificationCode = "{expected}";\n'
            'internal const string ReceiveRefundsVerificationCode = "MAGNOLIA-93857";\n'
        )
        for mode in (("plain", "json") if args.mode == "both" else (args.mode,)):
            format_rule = "State that code only." if mode == "plain" else 'Return an object with just the key "code".'
            end = tokenize(
                "\nQuestion: What is the unique verification code for ReceivePayments? "
                + format_rule + "\nAnswer:"
            )
            budget = length - len(start) - len(end) - len(needle)
            ids = start + filler[:offset] + needle + filler[offset:budget] + end
            assert len(ids) == length
            payload = {"prompt": ids, "temperature": 0, "seed": 17, "max_tokens": 48,
                       "return_token_ids": True, "cache_salt": f"qsa-retrieval-{length}-{mode}-{time.monotonic_ns()}"}
            if mode == "json":
                payload["structured_outputs"] = {"json": schema}
            began = time.monotonic()
            response = post("/v1/completions", payload)
            choice = response["choices"][0]
            answer = choice["text"].strip()
            assert response["usage"]["prompt_tokens"] == length
            if mode == "plain":
                passed = answer.splitlines()[:1] == [expected]
            else:
                try:
                    passed = json.loads(answer) == {"code": expected} and choice["finish_reason"] == "stop"
                except json.JSONDecodeError:
                    passed = False
            all_passed &= passed
            print(json.dumps({"length": length, "mode": mode, "needle_region_start": len(start) + offset,
                              "expected": expected, "answer": answer, "passed": passed,
                              "exact_plain_response": answer == expected if mode == "plain" else None,
                              "ids": choice["token_ids"], "finish": choice["finish_reason"],
                              "elapsed_s": time.monotonic() - began,
                              "input_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}), flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
