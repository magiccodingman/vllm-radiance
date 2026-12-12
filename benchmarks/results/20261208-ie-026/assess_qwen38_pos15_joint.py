"""Grade same-process controls, the committed row15 update, and downstream native boundaries."""

import argparse, json
from copy import deepcopy
from pathlib import Path
from assess_qwen38_position15 import read, partition, view_at, posview
from prepare_qwen38_position15_window import checksum
from assess_qwen38_attention_trace import focal_value


def assess(root):
    root = root.resolve()
    source = root.parent / "ie026-q38-pos15-target-vgusG2Kn"
    verifier = root.parent / "ie026-qwen38-first-on-b-KtslkZwK"
    keys = json.loads(
        Path(__file__)
        .with_name("qwen38-pos15-recurrent-joint-contract.json")
        .read_text()
    )
    mf = root / "target/inputs.sha256"
    cap = root / "capture/control"
    if (
        checksum(mf)
        != "bd50d1b9d92b05ae803e96de964bef1fdfb6ac56e51315f2aa076a26b80907f6"
    ):
        raise ValueError("wrong bundle")
    for ln in mf.read_text().splitlines():
        sha, path = ln.split("  ", 1)
        if checksum(Path(path)) != sha:
            raise ValueError("bundle drift")
    stream = json.loads((root / "restored-stream.json").read_bytes())
    if (
        (root / "exit-status.txt").read_text().strip() != "0"
        or (root / "watchdog-stop").exists()
        or stream["done"] is not True
        or stream["finish_events"] != 1
        or stream["content_chunks"] < 1
        or any(
            (cap / n).exists()
            for n in (
                "position15-enabled",
                "pos15-target-apply",
                "pos15-recurrent-apply",
            )
        )
    ):
        raise ValueError("incomplete final restoration")
    wires = read(root / "control.json")
    oldwire = read(source / "control.json")
    if (
        [v["arm"] for v in wires]
        != ["before", "stock", "noop", "apply", "apply", "noop", "stock", "after"]
        or any(v["exact"] is not True for v in wires)
        or wires[3]["sha256"] != wires[4]["sha256"]
        or any(
            wires[i]["sha256"] != oldwire[j]["sha256"]
            for i, j in ((0, 0), (1, 1), (2, 2), (5, 3), (6, 4), (7, 5))
        )
    ):
        raise ValueError("wire control changed")
    report = []
    for rank in (0, 1):
        rank_report = {"rank": rank}
        for kind in ("rank", "gdn0-rank", "layers-rank"):
            name = f"{kind}{rank}.jsonl"
            historical = partition(read(source / "capture/control" / name))
            groups = partition(read(cap / name))
            peer = read(verifier / "capture/mtp" / name)
            if len(groups) != 6 or groups[:3] != list(reversed(groups[3:])):
                raise ValueError("repeat native gate rejected")
            for ordinal, records in enumerate(groups):
                arm = ("stock", "noop", "apply", "apply", "noop", "stock")[ordinal]
                normalized = deepcopy(records)
                frozen = historical[0 if arm == "stock" else 1]
                if any(row["rank"] != rank for row in records) or [
                    x["step"] for x in normalized
                ] != [x["step"] for x in frozen]:
                    raise ValueError("native trace geometry changed")
                if kind == "gdn0-rank" and arm != "stock":
                    e = view_at(normalized, 15)
                    r = e["states"].pop("position15_recurrent")
                    key = keys[rank]["verifier" if arm == "apply" else "serial"]
                    if r != {
                        "rank": rank,
                        "joint": arm == "apply",
                        "entry": key["entry_state"],
                        "next": key["next_state"],
                        "output": key["output"],
                    }:
                        raise ValueError("commit custody failed")
                if arm != "apply" and normalized != frozen:
                    raise ValueError("historical control differs")
                if normalized[:2] != frozen[:2]:
                    raise ValueError("history ahead of intervention changed")
            if kind == "gdn0-rank":
                left = posview(view_at(groups[2], 15), 15)
                right = posview(view_at(peer, 15), 15)
                rank_report["gdn_vs_verifier"] = {
                    k: left[k] == v for k, v in right.items()
                }
                if not rank_report["gdn_vs_verifier"]["core"]:
                    raise ValueError(
                        "committed output did not reach the live core boundary"
                    )
            if kind == "layers-rank":
                l = view_at(groups[2], 15)
                r = view_at(peer, 15)
                li = l["positions"].index(15)
                ri = r["positions"].index(15)
                rank_report["different_layers"] = [
                    int(k)
                    for k in l["layers"]
                    if focal_value(l["layers"][k], li)
                    != focal_value(r["layers"][k], ri)
                ]
        report.append(rank_report)
    return {"candidate_wire": wires[3]["sha256"], "ranks": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(assess(parser.parse_args().root), indent=2))
