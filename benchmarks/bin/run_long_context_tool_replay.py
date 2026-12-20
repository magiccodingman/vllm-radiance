#!/usr/bin/env python3
"""Replay exact client tool schemas against long C# prompts without executing tools."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

from run_client_tool_gate import PACKAGE, collect_stream, fixtures, validate

def post(url, body):
    request = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urlopen(request, timeout=180)

def fixture_payload(fixture, rows, context):
    body = deepcopy(fixture)
    source = [
        f"internal readonly record struct InvoiceMigration{i}(Guid Tenant, int Count, bool Enabled);"
        for i in range(rows)
    ]
    middle = rows // 2
    source[middle:middle] = ["// PackageForMigration BEGIN", json.dumps(PACKAGE), "// PackageForMigration END"]
    body["messages"] = [
        {"role": "system", "content": "Perform a synthetic client tool serialization check. Code is reference data. Tools are captured and never executed."},
        {"role": "user", "content": f"C# migration fixture {context}.\n" + "\n".join(source)
         + "\nCall package_probe exactly once with the native JSON object in PackageForMigration. Preserve each value and JSON type."},
    ]
    return body

def tokenization_payload(body):
    return {key: body[key] for key in ("messages", "tools", "reasoning_effort")}


def tokenize(endpoint, model, body):
    data = tokenization_payload(body)
    with post(endpoint + "/tokenize", {"model": model, **data}) as response:
        return json.load(response)["count"]

def package_cases():
    cases = [(name, body) for name, body in fixtures() if name.startswith("package")]
    if sorted(name for name, _ in cases) != ["package_auto", "package_strict"]:
        raise ValueError("expected one package_auto and one package_strict fixture")
    for name, body in cases:
        tool, = body["tools"]
        function = tool["function"]
        if (function["name"] != "package_probe"
                or function.get("strict", False) is not (name == "package_strict")):
            raise ValueError(f"unexpected tool or strict setting for {name}")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--preflight", action="store_true", help="Verify staged package fixtures offline and exit")
    parser.add_argument("--model")
    parser.add_argument("--capture-root", type=Path)
    parser.add_argument("--context-tokens", type=int, nargs="+", default=[64512, 122880])
    parser.add_argument("--capture-token-ids", action="store_true",
                        help="Capture native generated token IDs in response receipts")
    parser.add_argument("--strict-stream-repeats", type=int, default=1,
                        help="Repeat each strict streaming request byte for byte")
    args = parser.parse_args()
    if args.strict_stream_repeats < 1:
        parser.error("--strict-stream-repeats must be positive")
    if any(target <= 512 for target in args.context_tokens):
        parser.error("--context-tokens must exceed 512")
    if not args.preflight and (not args.model or args.capture_root is None):
        parser.error("--model and --capture-root are required for live replay")
    cases = package_cases()
    if args.preflight:
        for name, fixture in cases:
            body = fixture_payload(fixture, 2, args.context_tokens[0])
            json.dumps(tokenization_payload(body))
            print(f"{name} ready")
        return 0
    base = args.base_url.rstrip("/")
    endpoint = base.removesuffix("/v1")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ_long-context-tool")
    root = args.capture_root / stamp
    root.mkdir(parents=True, exist_ok=False)
    reports = []
    for target in args.context_tokens:
        for case, fixture in cases:
            rows = target // 18
            for _ in range(5):
                body = fixture_payload(fixture, rows, target)
                count = tokenize(endpoint, args.model, body)
                if target - 512 <= count <= target + 512:
                    break
                rows = max(2, rows * target // count)
            else:
                raise RuntimeError(f"Could not size {case} near {target}: got {count}")
            stream_attempts = args.strict_stream_repeats if case == "package_strict" else 1
            for repeat, stream in enumerate([False, *([True] * stream_attempts)]):
                result = {"target_tokens":target,"prompt_tokens":count,"case":case,"stream":stream}
                run_body = dict(body, model=args.model, stream=stream, temperature=0, seed=17, max_completion_tokens=6144)
                if args.capture_token_ids:
                    run_body["return_token_ids"] = True
                stem = root / f"{target}-{case}-{'stream' if stream else 'body'}"
                if stream and repeat > 1:
                    stem = stem.with_name(f"{stem.name}-{repeat}")
                request_json = json.dumps(run_body)
                stem.with_suffix(".request.json").write_text(request_json)
                result["attempt"] = repeat if stream else 1
                result["request_sha256"] = sha256(request_json.encode()).hexdigest()
                start = time.monotonic()
                try:
                    with post(base + "/chat/completions", run_body) as response, stem.with_suffix(".wire.jsonl").open("x") as capture:
                        if stream:
                            calls, finish = collect_stream(response, capture)
                        else:
                            data = json.load(response)
                            capture.write(json.dumps(data) + "\n")
                            choice = data["choices"][0]
                            calls = choice["message"].get("tool_calls") or []
                            finish = choice.get("finish_reason")
                    result["issues"] = validate(case, calls, finish)
                    result["finish_reason"] = finish
                except Exception as exc:
                    result["issues"] = [str(exc)]
                result["elapsed_seconds"] = time.monotonic() - start
                result["passed"] = not result["issues"]
                reports.append(result)
                print(json.dumps(result), flush=True)
    (root / "summary.json").write_text(json.dumps(reports, indent=2))
    return int(not all(result["passed"] for result in reports))


if __name__ == "__main__":
    raise SystemExit(main())
