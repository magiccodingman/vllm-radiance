"""Read archived greedy receipts from the ai-deploy scratch root. No serving."""
import hashlib
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace

from check_qwen4_mtp_parity import compare, load

phase = "qwen4-phase2-9hTy70hW/"
paths = {
    "dec5": phase + "amd-mxfp4-dflash-precision-3zl7jTVP/tp2-direct/parity.jsonl",
    "dec5_graph": phase + "amd-mxfp4-tp2-direct-tool-replay-rLag4OYT/tp2-direct/parity.jsonl",
    "a07": "ie026-a07-target-only-LiFUNyfT/parity.jsonl",
    "a07_draft": "ie026-a07-dflash3-gates-P975YYMT/parity.jsonl",
    "r33_direct": "ie027-short-fldF3Yxv/direct/witness.jsonl",
    "r33_aligned": "ie027-aligned-xeK2jlGS/direct/witness.jsonl",
    "r33_draft": "ie027-short-fldF3Yxv/draft/witness.jsonl",
}
fields = ("prompt_token_ids", "token_ids", "text", "finish_reason")
result = {}
old = load(Path(paths["dec5"]))
for name, path in paths.items():
    p = Path(path)
    current = load(p)
    config = p.parent / "target" if name.startswith("a07") else p.parent
    env = dict(s.split("=", 1) for s in (config / "candidate.env").read_text().splitlines()
               if s.startswith("QWEN4_") and "=" in s)
    blocks = set(re.findall(r"kv lcm block sizes (\d+)", (p.parent / "server.log").read_text()))
    assert len(blocks) == 1
    row = dict(path=path, image=env["QWEN4_IMAGE"], checkpoint=Path(env["QWEN4_MODEL_DIR"]).name,
               context=int(env["QWEN4_CONTEXT"]), prefill=int(env["QWEN4_PREFILL_BUDGET"]),
               block=int(blocks.pop()), sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
               strict_matches={}, first_changes={})
    for ref in ("dec5", "a07", "r33_direct"):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "compare.json"
            compare(SimpleNamespace(reference=Path(paths[ref]), candidate=p, output=output))
            row["strict_matches"][ref] = json.loads(output.read_text())["matched"]
    for key, choice in current.items():
        prior = old[key]
        assert choice["prompt_token_ids"] == prior["prompt_token_ids"]
        assert all(choice[f] == current[key[0], 0][f] for f in fields)
        if choice["token_ids"] == prior["token_ids"]:
            continue
        i = next(i for i, (x, y) in enumerate(zip(prior["token_ids"], choice["token_ids"]))
                 if x != y)
        def gap(c):
            a, b = sorted(c["logprobs"]["top_logprobs"][i].values(), reverse=True)[:2]
            return a - b
        row["first_changes"].setdefault(key[0], []).append(
            dict(trial=key[1], position=i, historical_gap=gap(prior), observed_gap=gap(choice)))
    result[name] = row
assert len({v["checkpoint"] for v in result.values()}) == 1
print(json.dumps(result, indent=2))
