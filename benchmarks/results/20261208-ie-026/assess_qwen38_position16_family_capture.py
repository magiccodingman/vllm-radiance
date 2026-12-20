"""Bind 96 real convolution inputs and prior four-row packets to the frozen position-16 wire."""

import argparse
import json
from pathlib import Path
import torch
from assess_qwen38_later_family_live import check
from assess_qwen38_position16_side import grade as side_grade
from assess_qwen38_position15 import read
from assess_qwen38_conv_arithmetic import digest
from prepare_qwen38_position15_window import checksum

GDN = tuple(i for i in range(64) if i % 4 != 3)
MANIFEST = "43f289bc5701a01c65ea44ee33b81fc8376e88d1cfe40d57e58b4c883559b2e8"


def archived(base, layer, rank):
    if layer == 0:
        folder = "ie026-q38-pos15-rec-mtp-Nky2gRjf"
        name = f"rec15-mtp-rank{rank}.pt"
    else:
        folder = (
            "ie026-q38-l1rec-mtp-OYGA56bD"
            if layer == 1
            else "ie026-q38-p16-mtp-Qp2hB9jL"
        )
        name = f"rec15-layer{layer}-mtp-rank{rank}.pt"
    return base / folder / "capture/mtp" / name


def private(path, maximum):
    check(
        not path.is_symlink()
        and path.is_file()
        and not path.stat().st_mode & 0o077
        and 0 < path.stat().st_size <= maximum,
        "private artifact limits",
    )


def load_graded(root, receipt):
    """Load one graded cell and recheck custody without rescanning the 95 other cells."""
    root = root.resolve()
    l, r = receipt["layer"], receipt["rank"]
    check(
        l in GDN
        and r in (0, 1)
        and receipt["position"] == 16
        and receipt["packet_index"] == 2,
        "graded descriptor",
    )
    p = root / "capture/mtp" / f"pos16-conv-layer{l}-rank{r}.pt"
    ap = archived(root.parent, l, r)
    check(
        str(p) == receipt["conv_file"] and str(ap) == receipt["packet_file"],
        "graded provenance",
    )
    private(p, 128 * 1024)
    private(ap, 8 * 1024**2 + 65536)
    check(
        checksum(p) == receipt["conv_sha256"]
        and checksum(ap) == receipt["packet_sha256"],
        "raw files changed after grade",
    )
    live = torch.load(p, weights_only=True, map_location="cpu")
    packet = torch.load(ap, weights_only=True, map_location="cpu")
    check(
        (live["rank"], live["layer"], live["position"], live["index"]) == (r, l, 16, 2)
        and (packet["rank"], packet.get("layer", 0), packet["position"], packet["mode"])
        == (r, l, 15, "mtp"),
        "artifact binding",
    )
    check(
        (live["focal"]["entry"], live["focal"]["next"], live["focal"]["core"])
        == (receipt["entry_state"], receipt["next_state"], receipt["core"]),
        "graded focal state",
    )
    return live, packet


def grade(root):
    root = root.resolve()
    base = root.parent
    old = base / "ie026-q38-p16-mtp-Qp2hB9jL"
    side_grade(old, "mtp")
    mf = root / "target/inputs.sha256"
    check(checksum(mf) == MANIFEST, "sealed verifier")
    for line in mf.read_text().splitlines():
        h, p = line.split("  ", 1)
        check(checksum(Path(p)) == h, "source drift")
    stream = json.loads((root / "restored-stream.json").read_text())
    check(
        (root / "exit-status.txt").read_text().strip() == "0"
        and not (root / "watchdog-stop").exists()
        and stream["done"]
        and stream["content_chunks"] > 0
        and stream["finish_events"] == 1,
        "restoration",
    )
    cap = root / "capture/mtp"
    prior = old / "capture/mtp"
    check(
        read(root / "mtp.json") == read(old / "mtp.json")
        and not (cap / "position15-enabled").exists(),
        "full frozen wire",
    )
    check(
        {p.name for p in cap.glob("*.jsonl")}
        == {p.name for p in prior.glob("*.jsonl")},
        "trace inventory",
    )
    for p in prior.glob("*.jsonl"):
        check(read(cap / p.name) == read(p), "frozen numerical transcript " + p.name)
    new = {p.name for p in cap.glob("pos16-conv-*.pt")}
    check(
        new == {f"pos16-conv-layer{l}-rank{r}.pt" for l in GDN for r in (0, 1)}
        and not list(cap.glob("rec15-*.pt")),
        "exact raw inventory",
    )
    total = 0
    for name in new:
        private(cap / name, 128 * 1024)
        total += (cap / name).stat().st_size
    check(total <= 12 * 1024**2, "raw aggregate")
    out = []
    for l in GDN:
        for r in (0, 1):
            p = cap / f"pos16-conv-layer{l}-rank{r}.pt"
            ap = archived(base, l, r)
            private(ap, 8 * 1024**2 + 65536)
            row = torch.load(p, weights_only=True, map_location="cpu")
            rec = torch.load(ap, weights_only=True, map_location="cpu")
            check(
                (row["position"], row["layer"], row["rank"], row["index"])
                == (16, l, r, 2)
                and (
                    rec["position"],
                    rec.get("layer", 0),
                    rec["rank"],
                    rec["mode"],
                    rec["gated"],
                )
                == (15, l, r, "mtp", False),
                "role binding",
            )
            slots = row["slots"]
            check(
                len(slots) == len(set(slots)) == 4
                and min(slots) > 0
                and len(set(rec["slots"])) == 4,
                "slot ownership",
            )
            e = row["entry"]
            v = rec["values"]
            check(
                tuple(e["history"].shape) == (5120, 3)
                and tuple(e["weight"].shape) == (5120, 4)
                and tuple(e["current"].shape) == (5120,)
                and all(
                    e[k].dtype == torch.bfloat16
                    for k in ("current", "weight", "history")
                )
                and e["accepted"] == 1
                and e["bias"] is None
                and e["verifier_offset"] == 2
                and tuple(e["storage_shape"][1:]) == (5120, 6),
                "native conv geometry",
            )
            manifest = {
                k: digest(x.float() if k in ("A_log", "dt_bias") else x)
                for k, x in v.items()
            }
            check(
                manifest == row["recurrence"],
                "full archived packet data inconsistent " + str((l, r)),
            )
            f = row["focal"]
            check(
                f["entry"] == manifest["next_state"]
                and f["qkv"] == [digest(v[k][2]) for k in ("q", "k", "v")]
                and f["core"] == digest(v["native_output"][2]),
                "archive focal row and entry",
            )
            if l == 0:
                side = read(cap / f"position16-rank{r}.jsonl")[0]
                check(
                    f["next"] == side["state"]["post"]["following"]
                    and all(
                        side["conv"][k] == digest(e[k])
                        for k in ("current", "weight", "history")
                    ),
                    "independent layer-zero side",
                )
            out.append(
                dict(
                    layer=l,
                    rank=r,
                    position=16,
                    packet_index=2,
                    entry_state=f["entry"],
                    next_state=f["next"],
                    core=f["core"],
                    conv_sha256=checksum(p),
                    packet_sha256=checksum(ap),
                    conv_file=str(p),
                    packet_file=str(ap),
                )
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    print(json.dumps(grade(a.root), indent=2))
