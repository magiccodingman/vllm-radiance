"""Build matched forced histories from pinned MRCR. Do not publish prompts."""

from ladder import Path, json

data = list(map(json.loads, Path("data/mrcr.jsonl").open()))
for n, k in [(4, 32), (8, 64), (4, 128), (8, 214)]:
    cases = sorted(
        (r for r in data if r["n_needles"] == n),
        key=lambda r: abs(r["n_chars"] - k * 1024 * 3.6),
    )
    r = cases[1]
    messages = json.loads(r["prompt"])
    p = (
        "".join(
            "<|start|>" + m["role"] + "<|message|>" + m["content"] + "<|eot|>"
            for m in messages
        )
        + "<|start|>assistant to=user<|message|>"
        + r["answer"]
    )
    print(json.dumps({"prompt": p, "score_tail": 192, "source": f"{n}.{r['idx']}"}))
