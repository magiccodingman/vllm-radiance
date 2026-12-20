"""Grade position 16 as its own stream, keeping all original wires and numerical controls."""

import argparse
import json
from pathlib import Path
import torch
from assess_qwen38_conv_arithmetic import digest
from assess_qwen38_position15 import partition, read, view_at
from assess_qwen38_later_family_live import check
from prepare_qwen38_position15_window import checksum
from stage_qwen38_position16_side import PREV

MANIFEST = {
    "control": "ef477f50f3e57601d9444aa91556f885ae289e80ed55e5686a80ecb425184a72",
    "mtp": "9bb993a83ab1a35fcb08cc03bfa03eaec68ea53bc45c6d2c8dabcc0cb4633d6a",
}


def grade(root, role):
    root = root.resolve()
    old = root.parent / PREV[role][0]
    cap = root / "capture" / role
    prior = old / "capture" / role
    mf = root / "target/inputs.sha256"
    check(
        checksum(mf) == MANIFEST[role]
        and checksum(old / "target/inputs.sha256") == PREV[role][1],
        "sealed role",
    )
    for line in mf.read_text().splitlines():
        h, p = line.split("  ", 1)
        check(checksum(Path(p)) == h, "source fingerprint")
    stream = json.loads((root / "restored-stream.json").read_text())
    check(
        (root / "exit-status.txt").read_text().strip() == "0"
        and not (root / "watchdog-stop").exists()
        and stream["done"]
        and stream["content_chunks"] > 0
        and stream["finish_events"] == 1,
        "endpoint restoration",
    )
    check(read(root / f"{role}.json") == read(old / f"{role}.json"), "original wire")
    check(
        {p.name for p in cap.glob("*.jsonl")}
        == {p.name for p in prior.glob("*.jsonl")}
        | {f"position16-rank{r}.jsonl" for r in (0, 1)},
        "transcript inventory",
    )
    for name in prior.glob("*.jsonl"):
        check(read(cap / name.name) == read(name), "original transcript " + name.name)
    result = []
    for r in (0, 1):
        path = cap / f"position16-rank{r}.jsonl"
        check(
            not path.is_symlink()
            and not path.stat().st_mode & 0o077
            and 0 < path.stat().st_size <= 128 * 1024,
            "private side stream bound",
        )
        side = read(path)
        check(len(side) == (2 if role == "control" else 1), "marked ordinal")
        a = side[0]
        idx = 0 if role == "control" else 2
        width = 1 if role == "control" else 4
        check(
            (a["rank"], a["role"], a["position"], a["index"], a["width"])
            == (r, role, 16, idx, width)
            and set(a["layers"]) == {str(i) for i in range(64)},
            "focal binding",
        )
        for rec in side:
            slots = rec["state"]["post"]["slots"]
            check(
                len(slots) == len(set(slots)) == width
                and min(slots) > 0
                and slots[0] == rec["conv"]["slot"],
                "owned slot",
            )
            if role == "control":
                check(slots == rec["state"]["pre"]["slots"], "moved owned slot")
                groups = partition(read(cap / f"gdn0-rank{r}.jsonl"))
                mark = view_at(groups[6], 15)["states"]["position15_recurrent"]
                check(
                    rec["state"]["pre"]["entry"] == mark["next"],
                    "serial p15 state was not read at p16",
                )
            else:
                raw = (
                    root.parent
                    / "ie026-q38-pos15-rec-mtp-Nky2gRjf/capture/mtp"
                    / f"rec15-mtp-rank{r}.pt"
                )
                check(
                    not raw.is_symlink()
                    and not raw.stat().st_mode & 0o077
                    and 0 < raw.stat().st_size <= 8 * 1024**2,
                    "old raw custody",
                )
                sample = torch.load(raw, weights_only=True, map_location="cpu")
                v = sample["values"]
                check(
                    (
                        sample["rank"],
                        sample["mode"],
                        sample["position"],
                        sample["gated"],
                    )
                    == (r, "mtp", 15, False)
                    and len(set(sample["slots"])) == 4,
                    "old packet geometry",
                )
                check(
                    rec["state"]["post"]["entry"] == digest(v["next_state"])
                    and rec["rows"]["convolution_split"]
                    == [digest(v[k][2]) for k in ("q", "k", "v")]
                    and rec["rows"]["core"] == [digest(v["native_output"][2])],
                    "frozen authentic p16 or p15 carry",
                )
        # Slot IDs belong to their individual request. Compare all numerical fields between repeats.
        for rec in side:
            rec["conv"].pop("slot")
            for st in rec["state"].values():
                st.pop("slots")
        check(all(rec == a for rec in side), "side numerical repeat")
        result.append(a)
    return result


def compare(target, verifier):
    left = grade(target, "control")
    right = grade(verifier, "mtp")
    out = []
    for a, b in zip(left, right, strict=True):
        x, y = a["rows"], b["rows"]
        z = [i for i in range(64) if a["layers"][str(i)] != b["layers"][str(i)]]
        out.append(
            dict(
                rank=a["rank"],
                earliest_decoder=z[0] if z else None,
                carried_state=a["state"]["pre"]["entry"] == b["state"]["post"]["entry"],
                following_state=a["state"]["post"]["entry"]
                == b["state"]["post"]["following"],
                conv_inputs={
                    k: a["conv"][k] == b["conv"][k]
                    for k in ("history", "current", "weight")
                },
                row_outputs={
                    k: x[k] == y[k]
                    for k in (
                        "input",
                        "qkvz",
                        "ba",
                        "convolution_split",
                        "core",
                        "norm",
                        "output",
                    )
                },
                embedding=a["embedding"] == b["embedding"],
            )
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    p.add_argument("verifier", nargs="?", type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            compare(a.target, a.verifier)
            if a.verifier
            else [
                dict(rank=r["rank"], passed=True) for r in grade(a.target, "control")
            ],
            indent=2,
        )
    )
