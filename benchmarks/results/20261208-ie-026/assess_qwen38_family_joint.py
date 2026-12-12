"""Grade causal two-site recurrence with unchanged predecessors and passive layer two."""

import argparse, json
from pathlib import Path
from copy import deepcopy
from assess_qwen38_position15 import read, view_at, partition
from assess_qwen38_attention_trace import focal_value
from prepare_qwen38_position15_window import checksum


def assess(root):
    root = root.resolve()
    s = root.parent
    old = s / "ie026-q38-familylive-xPhfVF48"
    peer = s / "ie026-q38-familyconv-mtp-aaShkUFM/capture/mtp"
    mf = root / "target/inputs.sha256"
    stream = json.loads((root / "restored-stream.json").read_bytes())
    if (
        checksum(mf)
        != "b9ef57edc7a00f236345eb956671c6bad027cdd12d43ac9de5ccf1d07bbf0388"
        or (root / "exit-status.txt").read_text().strip() != "0"
        or (root / "watchdog-stop").exists()
        or not stream["done"]
        or stream["finish_events"] != 1
        or stream["content_chunks"] < 1
    ):
        raise ValueError("terminal or manifest drift")
    for ln in mf.read_text().splitlines():
        h, p = ln.split("  ", 1)
        if checksum(Path(p)) != h:
            raise ValueError("source drift")
    wires = read(root / "control.json")
    reference = read(old / "control.json")
    if (
        [x["arm"] for x in wires]
        != [
            "before",
            "stock",
            "noop",
            "joint",
            "conv1",
            "apply",
            "apply",
            "conv1",
            "joint",
            "noop",
            "stock",
            "after",
        ]
        or any(x["exact"] is not True for x in wires)
        or wires[5] != wires[6]
        or [x["sha256"] for x in wires[:5] + wires[7:]]
        != [x["sha256"] for x in reference]
    ):
        raise ValueError("wire control failed")
    keys = json.loads(
        Path(__file__)
        .with_name("qwen38-layer1-recurrent-joint-contract.json")
        .read_text()
    )
    reports = []
    for rank in (0, 1):
        cap = root / "capture/control"
        base = old / "capture/control"
        rr = {"rank": rank}
        for k in ("rank", "layers-rank", "gdn0-rank"):
            name = f"{k}{rank}.jsonl"
            gs = partition(read(cap / name))
            bs = partition(read(base / name))
            if len(gs) != 10 or gs[:5] != list(reversed(gs[5:])):
                raise ValueError("within-arm repeat or coverage error")
            for idx, g in enumerate(gs):
                norm = deepcopy(g)
                if k == "gdn0-rank" and idx in (3, 4, 5, 6):
                    f = view_at(norm, 15)
                    receipt = f["states"].pop("position15_recurrent_layer1")
                    applied = idx in (4, 5)
                    key = keys[rank]["verifier" if applied else "serial"]
                    if receipt != {
                        "rank": rank,
                        "joint": applied,
                        "entry": key["entry_state"],
                        "next": key["next_state"],
                        "output": key["output"],
                    }:
                        raise ValueError(
                            "rank or recurrent state/output custody failure"
                        )
                    if applied:
                        fam = f["states"]["family_pos15"]
                        if (
                            fam["1"]["applied"] is not True
                            or fam["2"]["applied"] is not False
                        ):
                            raise ValueError("convolution scope drift")
                        rr["layer2_passive"] = fam["2"]
                if idx not in (4, 5) and norm != bs[idx if idx < 4 else idx - 2]:
                    raise ValueError("historical native trace drift")
                if idx in (4, 5) and norm[:2] != bs[3][:2]:
                    raise ValueError("history before position15 changed")
            if k == "layers-rank":
                l = view_at(gs[4], 15)
                r = view_at(read(peer / name), 15)
                rr["unequal_layers"] = [
                    i
                    for i in range(64)
                    if focal_value(l["layers"][str(i)], l["positions"].index(15))
                    != focal_value(r["layers"][str(i)], r["positions"].index(15))
                ]
        name = f"layer1-rank{rank}.jsonl"
        g = read(cap / name)
        bs = read(base / name)
        v = read(peer / name)[0]
        if len(g) != 6 or g[:3] != list(reversed(g[3:])) or g[:2] + g[4:] != bs:
            raise ValueError("past layer1 control missing")
        rr["layer1_vs_verifier"] = {
            k: g[2]["rows"][k] == x for k, x in v["rows"].items()
        }
        if (
            not rr["layer1_vs_verifier"]["core"]
            or g[2]["states"]["effective_entry"] != v["states"]["effective_entry"]
        ):
            raise ValueError("live layer-one recurrent boundary differs")
        reports.append(rr)
    return dict(wire=wires[5]["sha256"], ranks=reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(assess(p.parse_args().root), indent=2))
