"""Grade the aligned layer-two convolution and authenticate its native target recurrence."""

import argparse, json
from pathlib import Path
from copy import deepcopy
import torch
from assess_qwen38_position15 import read, partition, view_at
from assess_qwen38_attention_trace import focal_value
from assess_qwen38_conv_arithmetic import digest
from prepare_qwen38_position15_window import checksum


def assess(root):
    root = root.resolve()
    source = root.parent / "ie026-q38-familyjoint-HEFKVoD1"
    verifier = root.parent / "ie026-q38-familyconv-mtp-aaShkUFM/capture/mtp"
    mf = root / "target/inputs.sha256"
    stream = json.loads((root / "restored-stream.json").read_bytes())
    if (
        checksum(mf)
        != "2aa0335d3afdd23d25e3323dfe1a92006b26e8662dab2205a8f34ea9a2ea7ee7"
        or (root / "exit-status.txt").read_text().strip() != "0"
        or (root / "watchdog-stop").exists()
        or not stream["done"]
        or stream["finish_events"] != 1
        or stream["content_chunks"] < 1
    ):
        raise ValueError("incomplete terminal custody")
    for line in mf.read_text().splitlines():
        sha, p = line.split("  ", 1)
        if checksum(Path(p)) != sha:
            raise ValueError("worker drift")
    w = read(root / "control.json")
    old = read(source / "control.json")
    if (
        [x["arm"] for x in w]
        != [
            "before",
            "stock",
            "noop",
            "joint",
            "conv1",
            "pair",
            "apply",
            "apply",
            "pair",
            "conv1",
            "joint",
            "noop",
            "stock",
            "after",
        ]
        or w[6] != w[7]
        or any(x["exact"] is not True for x in w)
        or [x["sha256"] for x in w[:6] + w[8:]] != [x["sha256"] for x in old]
    ):
        raise ValueError("historical wire changed")
    result = []
    cap = root / "capture/control"
    prior = source / "capture/control"
    contracts = json.loads(
        Path(__file__).with_name("qwen38-gdn-convolution-contracts.json").read_text()
    )
    for rank in (0, 1):
        r = {"rank": rank}
        for kind in ("rank", "layers-rank", "gdn0-rank"):
            name = f"{kind}{rank}.jsonl"
            groups = partition(read(cap / name))
            oldg = partition(read(prior / name))
            repeated = groups
            if kind == "gdn0-rank" and len(groups) == 12:
                repeated = deepcopy(groups)
                for ordinal in (5, 6):
                    view_at(repeated[ordinal], 15)["states"]["layer2_serial_recurrent"].pop("slot")
            if (
                len(groups) != 12
                or repeated[:6] != list(reversed(repeated[6:]))
                or groups[:5] + groups[7:] != oldg
            ):
                raise ValueError("stock or repeat native trace changed")
            if groups[5][:2] != oldg[4][:2]:
                raise ValueError("history before row15 changed")
            if kind == "gdn0-rank":
                st = view_at(groups[5], 15)["states"]
                base = view_at(oldg[4], 15)["states"]
                matched = deepcopy(st)
                recurrence = matched.pop("layer2_serial_recurrent")
                receipt = matched["family_pos15"].pop("2")
                baseline = deepcopy(base)
                baseline["family_pos15"].pop("2")
                ref = contracts[f"mtp-{rank}-2"]
                if (
                    matched != baseline
                    or receipt["rank"] != rank
                    or not receipt["applied"]
                    or not receipt["verifier_inputs_exact"]
                    or receipt["output"] != ref["output"]
                    or receipt["next_state"] != ref["serial_next"]
                ):
                    raise ValueError(
                        "upstream state or conditioned layer2 commit differs"
                    )
                ds = []
                for ordinal, suffix in ((5, ".pt"), (6, ".repeat.pt")):
                    recurrence = view_at(groups[ordinal], 15)["states"]["layer2_serial_recurrent"]
                    p = cap / f"rec15-layer2-control-rank{rank}{suffix}"
                    if (
                        p.is_symlink()
                        or p.stat().st_mode & 0o077
                        or not 0 < p.stat().st_size < 8 * 1024**2 + 65536
                    ):
                        raise ValueError("capture bounds")
                    raw = torch.load(p, map_location="cpu", weights_only=True)
                    if (
                        raw["layer"],
                        raw["mode"],
                        raw["position"],
                        raw["rank"],
                        tuple(raw["slots"]),
                        raw["gated"],
                    ) != (2, "control", 15, rank, (recurrence["slot"],), False):
                        raise ValueError("raw rank or slot attribution")
                    v = raw["values"]
                    fields = {k: digest(x) for k, x in v.items()}
                    if (
                        any(
                            fields[k] != value
                            for k, value in recurrence.items()
                            if k != "slot"
                        )
                        or fields["packed"] != ref["output"]
                    ):
                        raise ValueError("retained live recurrence hashes differ")
                    ds.append(fields)
                if ds[0] != ds[1]:
                    raise ValueError("repeat target effective state changed")
                r["serial_recurrent"] = ds[0]
            if kind == "layers-rank":
                a = view_at(groups[5], 15)
                b = view_at(read(verifier / name), 15)
                r["unequal_layers"] = [
                    i
                    for i in range(64)
                    if focal_value(a["layers"][str(i)], a["positions"].index(15))
                    != focal_value(b["layers"][str(i)], b["positions"].index(15))
                ]
        n = f"layer1-rank{rank}.jsonl"
        g = read(cap / n)
        oldg = read(prior / n)
        if (
            len(g) != 8
            or g[:4] != list(reversed(g[4:]))
            or g[:3] + g[5:] != oldg
            or g[3] != oldg[2]
        ):
            raise ValueError("layer1 upstream no longer matches")
        result.append(r)
    return {"wire": w[6]["sha256"], "ranks": result}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(assess(p.parse_args().root), indent=2))
