"""Paired objective-answer holdouts for the installed certified prefill route."""
import json
from pathlib import Path
import sys
from time import monotonic

from check_qwen4_packaged_natural import MODEL, digest, request


TASKS = {
    "csharp-checked": (
        "In C#, what exception does checked((byte)x) throw when int x = 256?",
        "OverflowException",
    ),
    "csharp-coalesce": (
        "What integer does this C# expression return? int? x = null; return x ?? 17;",
        "17",
    ),
    "csharp-dictionary": (
        'What integer is written? var d = new Dictionary<string,int>(); '
        'd["a"] = 2; d["a"] = 9; Console.Write(d.Count);',
        "1",
    ),
    "idempotent-event": (
        "A worker checks an event ID and applies it only when unseen, in a single transaction. "
        "Which property describes processing the identical event again: idempotent or commutative?",
        "idempotent",
    ),
}


def run(root):
    rows = []
    for name, (question, expected) in TASKS.items():
        prompt = f"Give only the exact answer, without quotes or punctuation.\n{question}\nAnswer:"
        for arm in ("stock", "cert", "cert", "stock"):
            tag = 700 + len(rows)
            payload = dict(model=MODEL, prompt=prompt, temperature=0, seed=125,
                           max_tokens=16, stop=["\n"], return_token_ids=True, logprobs=5,
                           request_id=f"ie026-mhm-{arm}-{tag}")
            start = monotonic()
            with request("/v1/completions", payload) as response:
                body = json.load(response)
            wall_ms = (monotonic() - start) * 1000
            choice, = body["choices"]
            count = body["usage"]["prompt_tokens"]
            if not 1 <= count <= 512 or not choice["token_ids"] or choice["finish_reason"] not in {"stop", "length"}:
                raise ValueError("Held-out answer is missing or outside the guarded geometry")
            rows.append(dict(task=name, arm=arm, tag=tag, prompt_tokens=count, wall_ms=wall_ms,
                             exact_answer=choice["text"].strip().casefold() == expected.casefold(),
                             wire_sha256=digest({key: choice[key]
                                                for key in ("token_ids", "text", "finish_reason", "logprobs")})))
    with (root / "answer-holdouts.json").open("x") as stream:
        json.dump(rows, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
