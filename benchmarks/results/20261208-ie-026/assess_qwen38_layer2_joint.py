"""Check genuine rank/slot records, all historical arms and the first remaining decoder boundary."""

from copy import deepcopy
import argparse, json
from pathlib import Path
import torch
from assess_qwen38_position15 import read, partition, view_at
from assess_qwen38_attention_trace import focal_value
from assess_qwen38_conv_arithmetic import digest
from prepare_qwen38_position15_window import checksum


def bind(group, cap, ordinal, rank, joint, second, expected):
    st = view_at(group, 15)["states"]
    detail = st["layer2_joint_recurrent" if joint else "layer2_serial_recurrent"]
    file = (
        cap
        / f"rec15-layer2-control-rank{rank}{'.r4d' if joint else ''}{'.repeat' if second else ''}.pt"
    )
    if (
        file.is_symlink()
        or file.stat().st_mode & 0o077
        or not 0 < file.stat().st_size < 8 * 1024**2 + 65536
    ):
        raise ValueError("unbounded capture")
    raw = torch.load(file, map_location="cpu", weights_only=True)
    if (
        raw["rank"],
        raw["mode"],
        raw["layer"],
        raw["position"],
        raw["gated"],
        tuple(raw["slots"]),
    ) != (rank, "control", 2, 15, False, (detail["slot"],)) or detail["slot"] <= 0:
        raise ValueError("invalid live rank or request-owned slot")
    v = raw["values"]
    if (
        any(digest(v[k]) != x for k, x in detail.items() if k != "slot")
        or any(
            digest(v[k].float() if k in ("A_log", "dt_bias") else v[k]) != x
            for k, x in expected.items()
            if k != "output"
        )
        or digest(v["native_output"]) != expected["output"]
    ):
        raise ValueError("retained output or next state differs")
    del detail["slot"]
    return st


def assess(
    root,
    contract,
    *,
    manifest_sha="e96428edac3d6f29b467f2f564b13d0275824b60977b3ec811f393304e0f2efd",
):
    root = root.resolve()
    s = root.parent
    source = s / "ie026-q38-l2conv-yOOGtjSN"
    peer = s / "ie026-q38-l2rec-mtp-WSBXsqR3/capture/mtp"
    mf = root / "target/inputs.sha256"
    stream = json.loads((root / "restored-stream.json").read_bytes())
    if (
        checksum(mf) != manifest_sha
        or checksum(contract)
        != "eeebf5dd8a64fc44504ec86e3f735631818601603775bf2a1b15f9e305c509e5"
        or (root / "exit-status.txt").read_text().strip() != "0"
        or (root / "watchdog-stop").exists()
        or not stream["done"]
        or stream["finish_events"] != 1
        or stream["content_chunks"] < 1
    ):
        raise ValueError("terminal/custody gate")
    for line in mf.read_text().splitlines():
        h, p = line.split("  ", 1)
        if checksum(Path(p)) != h:
            raise ValueError("source drift")
    wires = read(root / "control.json")
    oldw = read(source / "control.json")
    if (
        [r["arm"] for r in wires]
        != [
            "before",
            "stock",
            "noop",
            "joint",
            "conv1",
            "pair",
            "conv2",
            "apply",
            "apply",
            "conv2",
            "pair",
            "conv1",
            "joint",
            "noop",
            "stock",
            "after",
        ]
        or wires[7] != wires[8]
        or any(r["exact"] is not True for r in wires)
        or [r["sha256"] for r in wires[:7] + wires[9:]] != [r["sha256"] for r in oldw]
    ):
        raise ValueError("wire gate")
    refs = json.loads(contract.read_bytes())
    out = []
    cap = root / "capture/control"
    prior = source / "capture/control"
    for rank in (0, 1):
        rr = dict(rank=rank)
        for kind in ("rank", "layers-rank", "gdn0-rank"):
            n = f"{kind}{rank}.jsonl"
            g = partition(read(cap / n))
            old = partition(read(prior / n))
            if len(g) != 14 or len(old) != 12:
                raise ValueError("wrong packet count")
            if kind == "gdn0-rank":
                for i in (5, 6, 7, 8):
                    j = i in (6, 7)
                    exp = refs[rank]["verifier" if j else "serial"]
                    st = bind(g[i], cap, i, rank, j, i >= 7, exp)
                    mark = st.pop("position15_recurrent_layer2")
                    if mark != {
                        "rank": rank,
                        "joint": j,
                        "entry": exp["entry_state"],
                        "next": exp["next_state"],
                        "output": exp["output"],
                    }:
                        raise ValueError("wrong layer2 intervention")
                    if j:
                        lhs = deepcopy(st)
                        rhs = deepcopy(view_at(old[5], 15)["states"])
                        lhs.pop("layer2_joint_recurrent")
                        rhs.pop("layer2_serial_recurrent")
                        if lhs != rhs:
                            raise ValueError(
                                "earlier layer or convolution contract drift"
                            )
                        target = mark["output"]
                        peerf = view_at(read(peer / n), 15)
                        if target != peerf["states"]["layer2_core_consumer"]:
                            raise ValueError(
                                "core did not match live verifier consumer"
                            )
                for i in (5, 6):
                    bind(old[i], prior, i, rank, False, i == 6, refs[rank]["serial"])
            if (
                g[:7] != list(reversed(g[7:]))
                or g[:6] + g[8:] != old
                or g[6][:2] != old[5][:2]
            ):
                raise ValueError("frozen native controls or repeats drifted")
            if kind == "layers-rank":
                a = view_at(g[6], 15)
                b = view_at(read(peer / n), 15)
                rr["unequal_layers"] = [
                    i
                    for i in range(64)
                    if focal_value(a["layers"][str(i)], a["positions"].index(15))
                    != focal_value(b["layers"][str(i)], b["positions"].index(15))
                ]
        n = f"layer1-rank{rank}.jsonl"
        l = read(cap / n)
        old = read(prior / n)
        if (
            len(l) != 10
            or l[:4] + l[6:] != old
            or l[:5] != list(reversed(l[5:]))
            or l[4] != old[3]
        ):
            raise ValueError("upstream layer1 drift")
        out.append(rr)
    return {"candidate_wire": wires[7]["sha256"], "ranks": out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("contract", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.root, args.contract), indent=2))
