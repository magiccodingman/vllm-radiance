"""Bind the two new native packets to frozen verifier execution and private raw captures."""

import argparse
import json
from pathlib import Path
import torch
from assess_qwen38_family_conv import load
from assess_qwen38_later_family_live import assess, check
from assess_qwen38_conv_arithmetic import digest
from assess_qwen38_position15 import read, view_at
from prepare_qwen38_position15_window import checksum


DEFAULT_SHA = "fbb7c0afe63024abdaddbb963d28d9ec75d7b64aa6db19e37380776f7991a02d"
COHORT_SHA = "6c315707d45ce4890e3581993af59131015bc863c7cbdc88570622c66e3f616c"
NEXT = (8, 9, 10, 12, 13, 14)
MIDDLE_SHA = "52ac7e00809bcb390c3ab4120d13679a9a99d2b26651c1417cb6f9363127ef6a"


FINAL_SHA = "a9351daf7e76a1f5de6064fb4eee1309316d551a1071d3b102ec56d39b744105"


def grade(root, *, extra=(), manifest=DEFAULT_SHA):
    from stage_qwen38_gdn_segment_packet import (
        check_extra,
        MODEL_CONFIG,
        FINAL_SCOPE,
        MIDDLE_SCOPE,
        MIDDLE_COHORT,
    )

    final = manifest == FINAL_SHA
    middle = manifest == MIDDLE_SHA
    check_extra(
        extra,
        MODEL_CONFIG,
        scope=FINAL_SCOPE if final else MIDDLE_SCOPE if middle else None,
    )
    if extra:
        check(
            bool(manifest) and manifest != DEFAULT_SHA,
            "explicit cohort manifest required",
        )
    root = root.resolve()
    old = root.parent / "ie026-q38-l4-convlive-mtp-6e5bdc72"
    assess(old, "mtp")
    mf = root / "target/inputs.sha256"
    check(
        checksum(mf) == manifest,
        "fresh verifier manifest",
    )
    for line in mf.read_text().splitlines():
        h, p = line.split("  ", 1)
        check(checksum(Path(p)) == h, "sealed input")
    stream = json.loads((root / "restored-stream.json").read_bytes())
    check(
        (root / "exit-status.txt").read_text().strip() == "0"
        and not (root / "watchdog-stop").exists()
        and stream["done"]
        and stream["finish_events"] == 1
        and stream["content_chunks"] > 0,
        "terminal restoration",
    )
    cap = root / "capture/mtp"
    peer = old / "capture/mtp"
    check(
        not (cap / "position15-enabled").exists()
        and read(root / "mtp.json") == read(old / "mtp.json"),
        "frozen wire or marker",
    )
    if extra:
        previous = root.parent / "ie026-q38-gdn56-packet-6JPp7qmS"
        if final:
            previous = root.parent / "ie026-q38-gdn-middle-packet-pQ7u9LmE"
            grade(previous, extra=MIDDLE_COHORT, manifest=MIDDLE_SHA)
        elif middle:
            previous = root.parent / "ie026-q38-gdn-cohort-packet-uSr4bA9d"
            grade(previous, extra=NEXT, manifest=COHORT_SHA)
        else:
            grade(previous)
        peer = previous / "capture/mtp"
        sizes = 0
        for layer in extra:
            for rank in (0, 1):
                for name, max_size in (
                    (f"rec15-layer{layer}-mtp-rank{rank}.pt", 8 * 1024**2 + 65536),
                    (f"conv-l{layer}-rank{rank}-pos15.pt", 1024**2),
                ):
                    path = cap / name
                    check(
                        not path.is_symlink()
                        and path.is_file()
                        and not path.stat().st_mode & 0o077
                        and 0 < path.stat().st_size < max_size,
                        "unsafe cohort artifact",
                    )
                    sizes += path.stat().st_size
        check(
            sizes <= len(extra) * 10 * 1024**2,
            "cohort raw aggregate exceeds 10 MiB per site",
        )
    results = []
    for rank in (0, 1):
        for prefix in (
            "layer1-rank",
            "layer4-rank",
            "rank",
            "layers-rank",
            "gdn0-rank",
        ):
            name = f"{prefix}{rank}.jsonl"
            trace = read(cap / name)
            if prefix == "gdn0-rank":
                packet = view_at(trace, 15)
                check(
                    (packet["rank"], packet["step"], packet["positions"])
                    == (rank, 1, [14, 15]),
                    "first width4 packet",
                )
                for layer in extra or (5, 6):
                    en = packet["states"].pop(f"layer{layer}_verifier_entry")
                    ex = packet["states"].pop(f"layer{layer}_verifier_exit")
                    path = cap / f"rec15-layer{layer}-mtp-rank{rank}.pt"
                    check(
                        not path.is_symlink()
                        and not path.stat().st_mode & 0o077
                        and 0 < path.stat().st_size < 8 * 1024**2 + 65536,
                        "private receipt",
                    )
                    data = torch.load(path, weights_only=True, map_location="cpu")
                    check(
                        (
                            data["mode"],
                            data["layer"],
                            data["rank"],
                            data["position"],
                            data["gated"],
                        )
                        == ("mtp", layer, rank, 15, False),
                        "native descriptor",
                    )
                    v = data["values"]
                    slots = list(data["slots"])
                    check(
                        len(slots) == len(set(slots)) == 4 and min(slots) > 0,
                        "four owned slots",
                    )
                    ce, qkv = load(root, "mtp", layer, rank)
                    check(
                        ce["accepted"] == 1
                        and ce["verifier_offset"] == 1
                        and list(ce["current"].shape) == [5120]
                        and list(ce["history"].shape) == [5120, 3]
                        and list(ce["weight"].shape) == [5120, 4]
                        and ce["bias"] is None,
                        "conv descriptor",
                    )
                    words = [digest(v[k][1]) for k in ("q", "k", "v")]
                    check(
                        words == [digest(x) for x in qkv]
                        and en
                        == dict(
                            slot=slots[0],
                            accepted=1,
                            offset=1,
                            packet=digest(v["packet_entry"]),
                            qkv=words,
                            a=digest(v["a"]),
                            b=digest(v["b"]),
                        )
                        and ex
                        == dict(
                            slots=slots,
                            effective=digest(v["entry_state"]),
                            next=digest(v["next_state"]),
                            core=digest(v["native_output"][1]),
                        ),
                        "packet entries, slots or outputs",
                    )
                    if layer == 5:
                        historic, parts = load(old, "mtp", layer, rank)
                        check(
                            all(
                                torch.equal(ce[k], historic[k])
                                for k in ("current", "history", "weight")
                            )
                            and words == [digest(x) for x in parts],
                            "retained layer-five raw",
                        )
                    results.append(
                        dict(
                            layer=layer,
                            rank=rank,
                            entry=ex["effective"],
                            next=ex["next"],
                            output=ex["core"],
                        )
                    )
            check(trace == read(peer / name), "frozen worker transcript " + name)
    for layer in extra or (5, 6):
        check(
            len(list(cap.glob(f"rec15-layer{layer}-*.pt"))) == 2
            and len(list(cap.glob(f"conv-l{layer}-*.pt"))) == 2,
            "unexpected inventory",
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--next-cohort", action="store_true")
    group.add_argument("--middle-cohort", action="store_true")
    group.add_argument("--final-cohort", action="store_true")
    a = p.parse_args()
    from stage_qwen38_gdn_segment_packet import MIDDLE_COHORT, FINAL_COHORT

    options = (
        dict(extra=FINAL_COHORT, manifest=FINAL_SHA)
        if a.final_cohort
        else dict(extra=MIDDLE_COHORT, manifest=MIDDLE_SHA)
        if a.middle_cohort
        else dict(extra=NEXT, manifest=COHORT_SHA)
        if a.next_cohort
        else {}
    )
    print(json.dumps(grade(a.root, **options), indent=2))
