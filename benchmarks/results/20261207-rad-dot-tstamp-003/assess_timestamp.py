"""Bind exact forced histories to observed Timestamp ownership and geometry."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from qwen_r9700_lab.diagnostic_contract import authenticate, private_json
from qwen_r9700_lab.forced_history import ForcedHistory
from qwen_r9700_lab.natural_telemetry import exact_native_id, load_steps, request_telemetry
from qwen_r9700_lab.qwen4_forced_worker import native_logit_observations


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def controls(left, right):
    if left["history"] != right["history"]:
        raise ValueError("mismatched forced history")
    if [x["position"] for x in left["rows"]] != [x["position"] for x in right["rows"]]:
        raise ValueError("mismatched forced positions")
    return [
        {"position": a["position"], "logit_exact": a["logit"] == b["logit"],
         "head_exact": [x == y for x,y in zip(a["head"], b["head"], strict=True)]}
        for a,b in zip(left["rows"], right["rows"], strict=True)
    ]


def collect(root, label, raw, *, mixed=None):
    if mixed is None:
        mixed = label.startswith("mixed-")
    receipt = json.loads((root / f"{label}.json").read_text())
    if len(receipt) != (2 if mixed else 1):
        raise ValueError("wrong number of peer requests")
    histories = []
    for item in receipt:
        doc = private_json(root / "history" / f'{item["key"]}.json')
        authenticate(doc)
        history = ForcedHistory(tuple(doc["prefix"]), tuple(doc["suffix"]))
        if not item["exact"] or item["cached"] != 10880 or item["history_sha256"] != history.sha256 \
                or item["tokens"] != list(history.suffix[:6]):
            raise ValueError("the forced history or cache control did not pass")
        histories.append(history)
    item, history = receipt[-1], histories[-1]
    if len(history.prefix) != 12297:
        raise ValueError("unexpected exact focal token geometry")
    focal = "ie004-" + item["key"]
    peer = "ie004-" + receipt[0]["key"] if mixed else "not-an-admitted-peer"
    traces = request_telemetry(focal, peer, *load_steps(root / f"{label}.log"))
    schedule = []
    for step in traces["schedule"]:
        pattern = []
        for row in step["rows"]:
            role = "timestamp" if row["request"] == traces["request"] else "key" if exact_native_id(row["request"], peer) else "unexpected"
            if role == "unexpected" or (not mixed and role != "timestamp"):
                raise ValueError("unmatched peer in native step")
            pattern.append([role, row["before"], row["scheduled"], row["drafts"]])
        schedule.append(pattern)
    tensors = [
        native_logit_observations([r for r in data if exact_native_id(r["request"], focal)], history, 6)
        for data in raw
    ]
    rows = []
    for out, head0, head1 in zip(*tensors, strict=True):
        covering = [step for step in schedule if any(r[0]=="timestamp" and r[1]<=out.position<r[1]+r[2] for r in step)]
        if not covering:
            raise ValueError("forced position missing from native schedule")
        rows.append(dict(position=out.position, logit=out.value_sha256,
                         head=[head0.value_sha256, head1.value_sha256], steps=covering))
    wire = sha256(item["wire_text"].encode()).hexdigest()
    return {"history": history.sha256, "rows": rows,
            "wire": [item["finish"], wire], "cached": item["cached"]}


def main(run):
    lanes = ("target-mixed", "target-solo", "width-one-solo", "width-three-solo")
    traces = {}
    for lane in ("target", "width-one", "width-three"):
        root = run / lane
        raw = [load_rows(root / "evidence" / f) for f in
               ("raw-logits.jsonl", "head-input-rank-0.jsonl", "head-input-rank-1.jsonl")]
        modes = ("mixed", "solo") if lane == "target" else ("solo",)
        for mode in modes:
            traces[lane+"-"+mode] = [collect(root, f"{mode}-{i}", raw) for i in (0,1)]
    ref = traces["target-solo"][0]
    return {
        "traces": traces,
        "repeatability": {lane: controls(*traces[lane]) for lane in lanes},
        "relative_to_target_solo": {lane: [controls(ref, a) for a in traces[lane]] for lane in lanes},
    }


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2))
