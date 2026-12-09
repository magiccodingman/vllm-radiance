"""Check mixed JSON-schema and native Qwen4 tool calls on the lab endpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

from run_kv_offload_restore_gate import request_json
from run_natural_panel import MODEL, SERVER, drained_sizes


def object_schema(key, value_type):
    return {"type": "object", "properties": {key: {"type": value_type}},
            "required": [key], "additionalProperties": False}


CASES = {
    "json": (
        'Return one JSON object with the field "count" set to 3.',
        {"structured_outputs": {"json": object_schema("count", "integer")}},
    ),
    "tool": (
        "Call lookup_city for Tokyo. Use the tool before answering.",
        {"tools": [{"type": "function", "function": {
            "name": "lookup_city", "description": "Looks up a city",
            "parameters": object_schema("city", "string"),
        }}], "tool_choice": "auto"},
    ),
}


def parse_choice(case, response):
    choice, = response["choices"]
    message = choice["message"]
    finish = choice["finish_reason"]
    if case == "json":
        value = json.loads(message["content"])
        valid = (type(value) is dict and value.keys() == {"count"}
                 and type(value["count"]) is int and value["count"] == 3 and finish == "stop")
    else:
        call, = message["tool_calls"]
        function = call["function"]
        value = dict(name=function["name"], arguments=json.loads(function["arguments"]))
        valid = value == {"name": "lookup_city", "arguments": {"city": "Tokyo"}} and finish == "tool_calls"
    return dict(valid=valid, value=value, finish=finish)


def token_digest(ids):
    if not isinstance(ids, list) or not ids or any(type(token) is not int or token < 0 for token in ids):
        return None
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def run(root, scoped, reference=None):
    marker = root / "captures" / "ie024-graph-scope.json"
    trails = [marker.parent / f"ie023-natural-rank{rank}.jsonl" for rank in range(2)]
    offsets = [p.stat().st_size if p.exists() else 0 for p in trails]
    jobs = []
    plan = {}
    for trial in range(3):
        for case, (prompt, options) in CASES.items():
            owner = f"ie024-chat-{uuid4().hex}"
            template = dict(model=MODEL, messages=[{"role": "user", "content": prompt}],
                            chat_template_kwargs={"enable_thinking": False})
            if "tools" in options:
                template["tools"] = options["tools"]
            tokens = request_json("POST", SERVER + "/tokenize", template, timeout=30)["tokens"]
            plan[owner] = [len(tokens), len(tokens) + 35]
            jobs.append((case, trial, len(tokens), dict(template, **options, request_id=owner,
                         cache_salt=owner, temperature=0, seed=20260823, max_tokens=36, return_token_ids=True)))
    if scoped:
        with marker.open("x") as stream:
            json.dump(plan, stream)

    def request(job):
        case, trial, count, body = job
        response = request_json("POST", SERVER + "/v1/chat/completions", body, timeout=90)
        try:
            parsed = parse_choice(case, response)
        except (ValueError, KeyError, TypeError) as error:
            parsed = dict(valid=False, error=type(error).__name__)
        prompt_ids = token_digest(response.get("prompt_token_ids"))
        output_ids = token_digest(response["choices"][0].get("token_ids"))
        return dict(case=case, trial=trial, prompt_count_exact=response["usage"]["prompt_tokens"] == count,
                    prompt_ids_sha256=prompt_ids, output_ids_sha256=output_ids, **parsed)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [result for index in range(0, len(jobs), 2)
                   for result in pool.map(request, jobs[index:index+2])]
    drained_sizes(trails)
    traces = []
    for path, offset in zip(trails, offsets, strict=True):
        if not path.exists():
            traces.append([])
            continue
        with path.open() as stream:
            stream.seek(offset)
            traces.append(list(map(json.loads, stream)))
    proven_mixed = bool(traces[0]) and traces[0] == traces[1] and any(
        row["graph_mode"] == "FULL" and row["selected"] > 1
        and len({cell[0] for cell in row["rows"]}) == 2 for row in traces[0]
    )
    good = all(x["valid"] and x["prompt_count_exact"] and x["prompt_ids_sha256"]
               and x["output_ids_sha256"] for x in results)
    exact_reference = None
    if reference is not None:
        old = json.loads(reference.read_text())
        exact_reference = old["valid"] and results == old["results"]
    print(json.dumps(dict(results=results, valid=good, matched_mixed_full_graph=proven_mixed,
                          exact_reference=exact_reference), indent=2))
    return int(not good or (scoped and not proven_mixed) or exact_reference is False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--scoped", action="store_true")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    raise SystemExit(run(args.directory, args.scoped, args.reference))
