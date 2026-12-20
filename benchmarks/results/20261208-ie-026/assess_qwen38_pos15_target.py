"""Authenticate the narrow convolution intervention and describe its downstream effect."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from assess_qwen38_position15 import partition, read, view_at, posview
from stage_qwen38_pos15_target import CONTRACT


def assess(root):
    cap = root / "capture/control"
    s = root.parent
    stock = s / "ie026-qwen38-pos15-control-final-XowVlqlt/capture/control"
    peer = s / "ie026-qwen38-first-on-b-KtslkZwK/capture/mtp"
    refs = json.loads(Path(__file__).with_name(CONTRACT).read_text())
    restore = json.loads((root / "restored-stream.json").read_bytes())
    wires = read(root / "control.json")
    if (
        sha256((root / "target/qwen_gdn_linear_attn.py").read_bytes()).hexdigest()
        != "4507fbac7e1d2add9e527a2dd32f46891617bd8d8f3dbab8c27de7bf34a70738"
        or (root / "exit-status.txt").read_text().strip() != "0"
        or (root / "watchdog-stop").exists()
        or any((cap / k).exists() for k in ("position15-enabled", "pos15-target-apply"))
        or restore["done"] is not True
        or restore["finish_events"] != 1
        or restore["content_chunks"] < 1
        or [w["arm"] for w in wires]
        != ["before", "noop", "apply", "apply", "noop", "after"]
        or any(w["exact"] is not True for w in wires)
        or wires[0]["sha256"] != wires[5]["sha256"]
        or wires[0]["sha256"]
        != "b8e5b0202e2c0e05037885f25a02af4ed76f3b4734dddecb09a8877a8ee4b4e4"
        or wires[1]["sha256"] != wires[4]["sha256"]
        or wires[1]["sha256"]
        != "6f28eb7f129b0e73453f1cadbdd2b432c4358dde882b10488e81efe9ac2d4282"
        or wires[2]["sha256"] != wires[3]["sha256"]
    ):
        raise ValueError("wire, release or target-source custody failed")
    result = []
    for rank in (0, 1):
        for kind in ("rank", "gdn0-rank", "layers-rank"):
            name = f"{kind}{rank}.jsonl"
            groups = partition(read(cap / name))
            frozen = partition(read(stock / name))[1]
            if len(groups) != 4 or groups[1] != groups[2] or groups[0] != groups[3]:
                raise ValueError("native repeated group differs")
            for idx, g in enumerate(groups):
                if [e["step"] for e in g] != [e["step"] for e in frozen] or any(
                    e["rank"] != rank for e in g
                ):
                    raise ValueError("capture stream geometry changed")
                normalized = deepcopy(g)
                if kind == "gdn0-rank":
                    event = view_at(normalized, 15)
                    mark = event["states"].pop("position15_convolution")
                    applying = idx in (1, 2)
                    if mark != {
                        "rank": rank,
                        "apply": applying,
                        "output": refs["mtp" if applying else "control"][rank][
                            "native_qkv"
                        ],
                    }:
                        raise ValueError("attachment missing at exact rank and role")
                if idx in (0, 3) and normalized != frozen:
                    raise ValueError("passive historical trace changed")
                if [e for e in normalized if e["step"] < 2] != [
                    e for e in frozen if e["step"] < 2
                ]:
                    raise ValueError("upstream native history changed")
            if kind == "gdn0-rank":
                focal = view_at(groups[1], 15)
                pre = posview(view_at(frozen, 15), 15)
                applied = posview(focal, 15)
                baseline = posview(view_at(read(peer / name), 15), 15)
                if (
                    any(
                        pre[k] != applied[k]
                        for k in ("input", "qkvz", "ba", "convolution_operands", "z")
                    )
                    or applied["convolution_split"] != baseline["convolution_split"]
                ):
                    raise ValueError("input or native verifier output mismatch")
                result.append(
                    {
                        "rank": rank,
                        "versus_frozen_verifier": {
                            k: v == baseline[k]
                            for k, v in applied.items()
                            if k in baseline
                        },
                    }
                )
    return {
        "ranks": result,
        "candidate_wire": wires[2]["sha256"],
        "candidate_matches_historical_marked_target": wires[1]["sha256"]
        == wires[2]["sha256"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(assess(p.parse_args().root), indent=2))
