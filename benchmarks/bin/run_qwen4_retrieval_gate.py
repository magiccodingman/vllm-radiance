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
    parser.add_argument("--chat", action="store_true",
                        help="Separate native chat diagnostic with the raw prompt as user content")
    parser.add_argument("--stream", action="store_true", help="Reassemble server-sent events")
    parser.add_argument("--length", type=int, nargs="+", choices=(8192, 32512, 65024, 130048))
    return parser.parse_args()

def collect_stream(response, chat=False):
    text_parts = []
    ids = []
    finish = None
    usage = None
    done = False
    for line in response:
        if not line.startswith(b"data: "):
            continue
        data = line[6:].strip()
        if data == b"[DONE]":
            done = True
            break
        event = json.loads(data)
        usage = event.get("usage") or usage
        for choice in event["choices"]:
            content = choice.get("delta", {}).get("content") if chat else choice.get("text")
            text_parts.append(content or "")
            ids.extend(choice.get("token_ids") or [])
            finish = choice.get("finish_reason") or finish
    if not done or usage is None or finish is None or len(ids) != usage["completion_tokens"]:
        raise ValueError("Incomplete completion stream or token accounting")
    return {"choices": [{"text": "".join(text_parts), "token_ids": ids, "finish_reason": finish}],
            "usage": usage}


def main():
    args = arguments()

    def post(path, body):
        data = json.dumps({"model": args.model, **body}).encode()
        request = Request(args.base_url.rstrip("/") + path, data=data, headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=180) as response:
            return collect_stream(response, args.chat) if body.get("stream") else json.load(response)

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
            if args.stream:
                payload.update(stream=True, stream_options={"include_usage": True})
            user_ids = ids
            path = "/v1/completions"
            if args.chat:
                path = "/v1/chat/completions"
                content = post("/detokenize", {"tokens": ids})["prompt"]
                user_ids = tokenize(content)
                if post("/detokenize", {"tokens": user_ids})["prompt"] != content:
                    raise ValueError("Chat user content failed text round trip")
                del payload["prompt"]
                payload.update(messages=[{"role": "user", "content": content}],
                               chat_template_kwargs={"enable_thinking": False})
            began = time.monotonic()
            response = post(path, payload)
            choice = response["choices"][0]
            if args.chat and not args.stream:
                answer = (choice["message"]["content"] or "").strip()
            else:
                answer = choice["text"].strip()
            prompt_tokens = response["usage"]["prompt_tokens"]
            if not args.chat:
                assert prompt_tokens == length
            if len(choice["token_ids"]) != response["usage"]["completion_tokens"]:
                raise ValueError("Completion token count mismatch")
            if mode == "plain":
                passed = answer.splitlines()[:1] == [expected]
                if args.chat:
                    passed = answer == expected and choice["finish_reason"] == "stop"
            else:
                try:
                    passed = json.loads(answer) == {"code": expected} and choice["finish_reason"] == "stop"
                except json.JSONDecodeError:
                    passed = False
            all_passed &= passed
            print(json.dumps({"length": length, "mode": mode, "endpoint": path,
                              "prompt_tokens": prompt_tokens, "user_ids_exact": user_ids == ids,
                              "user_ids_sha256": hashlib.sha256(json.dumps(user_ids).encode()).hexdigest(), "needle_region_start": len(start) + offset,
                              "expected": expected, "answer": answer, "passed": passed, "stream": args.stream,
                              "exact_plain_response": answer == expected if mode == "plain" else None,
                              "ids": choice["token_ids"], "finish": choice["finish_reason"],
                              "elapsed_s": time.monotonic() - began,
                              "input_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}), flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
