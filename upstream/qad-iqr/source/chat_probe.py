"""Opt-in template syntax bridge. Verify rendered bytes before any chat sampling."""

from pathlib import Path
from serve_screen import request
import json
import urllib.error

root = Path(__file__).resolve().parents[1]


def prepare():
    s = (root / "checkpoints/INT4/chat_template.jinja").read_text()
    assert s.count("sameas false") == 3
    t = s.replace("sameas false", "false")
    (root / "recipes/muse-false.jinja").write_text(t)


def probe(dest):
    data = json.loads((root / "benchmarks/behavior-panel.json").read_text())
    rows = []
    for task in data:
        key = task["key"]
        spec = task["spec"]
        for m in spec["messages"]:
            for t in m.get("tool_calls", []):
                t["function"]["arguments"] = json.dumps(
                    t["function"]["arguments"], separators=(",", ":")
                )
        payload = dict(
            model="muse",
            temperature=0,
            max_tokens=task["max_tokens"],
            reasoning_effort="low",
            chat_template_kwargs={"current_date": "2026-12-20"},
            **spec,
        )
        r = {"key": key}
        rows.append(r)
        try:
            with request("/apply-template", payload) as resp:
                text = json.load(resp)["prompt"]
            r["same_bytes"] = text == task["prompt"]
            r["bos_omitted"] = ("<|begin_of_text|>" + text) == task["prompt"]
            if not (r["same_bytes"] or r["bos_omitted"]):
                (dest / f"{key}.prompt").write_text(text)
                r["first_diff"] = next(
                    (i for i, (a, b) in enumerate(zip(text, task["prompt"])) if a != b),
                    min(len(text), len(task["prompt"])),
                )
                continue
            with request(
                "/tokenize",
                dict(
                    payload,
                    add_special_tokens=True,
                    chat_template_kwargs=dict(
                        payload["chat_template_kwargs"], reasoning_effort="low"
                    ),
                ),
            ) as resp:
                tokens = json.load(resp)["tokens"]
            r["same_ids"] = tokens == task["ids"]
            r["first_ids"] = tokens[:4]
            r["token_count"] = len(tokens)
            r["mismatch"] = next(
                (
                    [i, x, y]
                    for i, (x, y) in enumerate(zip(tokens, task["ids"]))
                    if x != y
                ),
                None,
            )
            with request(
                "/tokenize", dict(model="muse", prompt=text, add_special_tokens=True)
            ) as resp:
                r["rendered_ids"] = json.load(resp)["tokens"] == task["ids"]
            if r["same_ids"] and key in ("reason", "lookup", "retry", "json"):
                with request("/v1/chat/completions", payload) as resp:
                    obj = json.load(resp)
                (dest / f"{key}.json").write_text(json.dumps(obj, indent=2))
                r["finish"] = obj["choices"][0]["finish_reason"]
        except urllib.error.HTTPError as e:
            r["error"] = [e.code, e.read().decode()[:500]]
    (dest / "comparison.json").write_text(json.dumps(rows, indent=2))
    print(rows[0], rows[-3], flush=True)


if __name__ == "__main__":
    prepare()
