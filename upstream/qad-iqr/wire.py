import json
import sys
from pathlib import Path

out = {}
for wd in Path(sys.argv[1]).glob("apps-*"):
    p = wd / "result/service"
    if not (p / "comparison.json").exists():
        continue
    a = json.loads((p / "comparison.json").read_text())
    v = {"ids": sum(i.get("same_ids", False) for i in a), "count": len(a)}
    for key in ["lookup", "retry", "reason", "json"]:
        f = p / (key + ".json")
        if not f.exists():
            v[key] = "not issued"
            continue
        c = json.loads(f.read_text())["choices"][0]
        m = c["message"]
        if key in ("lookup", "retry"):
            calls = m.get("tool_calls") or []
            v[key] = (
                c["finish_reason"] == "tool_calls"
                and len(calls) == 1
                and calls[0]["function"]["name"] == "lookup_run"
                and json.loads(calls[0]["function"]["arguments"])
                == (
                    {"project": "Quartz", "run": 314}
                    if key == "lookup"
                    else {"project": "Nova", "run": 48}
                )
            )
        elif key == "reason":
            v[key] = (
                c["finish_reason"] == "stop"
                and (m.get("content") or "").strip() == "29"
            )
        else:
            try:
                j = json.loads(m.get("content") or "")
            except ValueError:
                j = None
            v[key] = (
                c["finish_reason"] == "stop"
                and j == {"project": "Delta", "failures": 2, "passing": False}
                and j["passing"] is False
                and type(j["failures"]) is int
            )
    out[wd.name] = v
    print(wd.name, v)
Path("receipts/wire.json").write_text(json.dumps(out, indent=2))
