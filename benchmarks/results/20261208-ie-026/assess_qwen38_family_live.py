"""Preserve every previous target control while grading the newly scoped GDN convolution."""

import argparse, json
from copy import deepcopy
from pathlib import Path
from assess_qwen38_position15 import read, view_at, partition
from prepare_qwen38_position15_window import checksum


def assess(root):
    s = root.resolve().parent
    baseline = s / "ie026-q38-familyconv-control-aaShkUFM"
    verifier = s / "ie026-q38-familyconv-mtp-aaShkUFM"
    old = baseline / "capture/control"
    peer = verifier / "capture/mtp"
    cap = root / "capture/control"
    stream = json.loads((root / "restored-stream.json").read_bytes())
    mf = root / "target/inputs.sha256"
    if (
        checksum(mf)
        != "7114367958547dc4c5d0d745eda8167e86413991be69e1a05d61fd6451c9049b"
        or (root / "exit-status.txt").read_text().strip() != "0"
        or (root / "watchdog-stop").exists()
        or not stream["done"]
        or stream["finish_events"] != 1
        or stream["content_chunks"] < 1
    ):
        raise ValueError("terminal/source gate rejected")
    for ln in mf.read_text().splitlines():
        h, p = ln.split("  ", 1)
        if checksum(Path(p)) != h:
            raise ValueError("sealed input changed")
    wires = read(root / "control.json")
    oldwire = read(baseline / "control.json")
    if (
        [w["arm"] for w in wires]
        != [
            "before",
            "stock",
            "noop",
            "joint",
            "apply",
            "apply",
            "joint",
            "noop",
            "stock",
            "after",
        ]
        or any(w["exact"] is not True for w in wires)
        or wires[4] != wires[5]
        or [w["sha256"] for w in wires[:4] + wires[6:]]
        != [w["sha256"] for w in oldwire]
    ):
        raise ValueError("historical wire drift")
    refs = json.loads(
        Path(__file__).with_name("qwen38-gdn-convolution-contracts.json").read_text()
    )
    report = []
    for rank in (0, 1):
        rr = dict(rank=rank)
        for kind in ("rank", "gdn0-rank", "layers-rank"):
            fn = f"{kind}{rank}.jsonl"
            gs = partition(read(cap / fn))
            base = partition(read(old / fn))
            if len(gs) != 8 or gs[:4] != list(reversed(gs[4:])):
                raise ValueError("same-process trigger/repeat drift")
            for idx, g in enumerate(gs):
                norm = deepcopy(g)
                if kind == "gdn0-rank" and idx in (2, 3, 4, 5):
                    f = view_at(norm, 15)
                    info = f["states"].pop("family_pos15")
                    one = info["1"]
                    two = info["2"]
                    enabled = idx in (3, 4)
                    if (
                        set(info) != {"1", "2"}
                        or one["rank"] != rank
                        or two["rank"] != rank
                        or one["applied"] != enabled
                        or two["applied"] is not False
                        or not one["target_inputs_exact"]
                        or not one["verifier_inputs_exact"]
                        or one["next_state"] != refs[f"control-{rank}-1"]["serial_next"]
                        or one["output"]
                        != refs[f"{'mtp' if enabled else 'control'}-{rank}-1"]["output"]
                    ):
                        raise ValueError(
                            "wrong family site, output or next-state update"
                        )
                    if enabled:
                        rr["heldout_layer2"] = two
                if idx not in (3, 4) and norm != base[idx if idx < 3 else idx - 2]:
                    raise ValueError("frozen native control drift")
                if idx in (3, 4) and norm[:2] != base[2][:2]:
                    raise ValueError("history ahead of row15 changed")
        fn = f"layer1-rank{rank}.jsonl"
        layer = read(cap / fn)
        other = read(peer / fn)[0]
        if (
            len(layer) != 4
            or layer[:2] != list(reversed(layer[2:]))
            or [layer[0], layer[3]] != read(old / fn)
        ):
            raise ValueError("layer1 native observation controls drift")
        new = layer[1]
        rr["layer1_vs_verifier"] = {
            k: new["rows"][k] == other["rows"][k] for k in other["rows"]
        }
        rr["layer1_effective_entry_exact"] = (
            new["states"]["effective_entry"] == other["states"]["effective_entry"]
        )
        if not all(
            rr["layer1_vs_verifier"][k]
            for k in ("conv_current", "convolution_operands", "convolution_split")
        ):
            raise ValueError("candidate failed to reach live verifier split")
        report.append(rr)
    return {"wire": wires[4]["sha256"], "ranks": report}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(assess(p.parse_args().root), indent=2))
