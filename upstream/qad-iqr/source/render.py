from transformers import AutoTokenizer
from behavior import tasklist
from pathlib import Path
import json
import hashlib

root = Path(__file__).resolve().parents[1]
tok = AutoTokenizer.from_pretrained(root / "checkpoints/INT4", local_files_only=True)
rows = []
for k, spec, n in tasklist():
    for msg in spec["messages"]:
        for t in msg.get("tool_calls", []):
            t["function"]["arguments"] = json.loads(t["function"]["arguments"])
    kw = dict(
        tools=spec.get("tools"),
        add_generation_prompt=True,
        reasoning_effort="low",
        current_date="2026-12-20",
    )
    prompt = tok.apply_chat_template(spec["messages"], tokenize=False, **kw)
    ids = tok.encode(prompt, add_special_tokens=False)
    assert ids[0] == 200000 and ids.count(200000) == 1
    print(k, len(ids), flush=True)
    assert len(ids) + n <= 33024
    rows.append(dict(key=k, ids=ids, spec=spec, prompt=prompt, max_tokens=n))
p = root / "benchmarks/behavior-panel.json"
blob = json.dumps(rows, indent=2).encode()
if p.exists():
    assert p.read_bytes() == blob
else:
    p.write_bytes(blob)
print(hashlib.sha256(blob).hexdigest())
