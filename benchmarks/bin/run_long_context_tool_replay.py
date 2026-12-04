#!/usr/bin/env python3
"""Replay exact client tool schemas against long C# prompts without executing tools."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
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

def tokenize(endpoint, model, body):
    data = {key: body[key] for key in ("messages", "tools", "reasoning_effort")}
    with post(endpoint + "/tokenize", {"model": model, **data}) as response:
        return json.load(response)["count"]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--capture-root", required=True, type=Path)
    parser.add_argument("--context-tokens", type=int, nargs="+", default=[64512, 122880])
    args = parser.parse_args()
    if any(target <= 512 for target in args.context_tokens):
        parser.error("--context-tokens must exceed 512")
    base = args.base_url.rstrip("/")
    endpoint = base.removesuffix("/v1")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ_long-context-tool")
    root = args.capture_root / stamp
    root.mkdir(parents=True, exist_ok=False)
    reports = []
    for target in args.context_tokens:
        for case, fixture in (pair for pair in fixtures() if pair[0].startswith("package")):
            rows = target // 18
            for _ in range(5):
                body = fixture_payload(fixture, rows, target)
                count = tokenize(endpoint, args.model, body)
                if target - 512 <= count <= target + 512:
                    break
                rows = max(2, rows * target // count)
            else:
                raise RuntimeError(f"Could not size {case} near {target}: got {count}")
            for stream in (False, True):
                result = {"target_tokens":target,"prompt_tokens":count,"case":case,"stream":stream}
                run_body = dict(body, model=args.model, stream=stream, temperature=0, seed=17, max_completion_tokens=6144)
                stem = root / f"{target}-{case}-{'stream' if stream else 'body'}"
                stem.with_suffix(".request.json").write_text(json.dumps(run_body))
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
