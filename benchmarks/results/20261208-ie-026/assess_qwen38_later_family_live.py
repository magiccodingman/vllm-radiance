"""Admit retained layer-four recurrence operands only under the original control wires."""

import argparse, json
from pathlib import Path
import torch
from assess_qwen38_conv_arithmetic import digest
from assess_qwen38_position15 import partition, read, view_at
from prepare_qwen38_position15_window import checksum

MANIFEST = {
    "control": "8f04e69f31ceb56ff179e13bb19ec1508bab8b8caa7c9def154121446f9ff558",
    "mtp": "38b3433f7c801d99a1f809f01a3ada2a62db532c64f1ceeeb4c05ca9fbad0751",
}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def raw(path, rank, role):
    check(
        not path.is_symlink()
        and path.is_file()
        and not path.stat().st_mode & 0o077
        and 0 < path.stat().st_size < 8 * 1024**2 + 65536,
        "unbounded raw",
    )
    rec = torch.load(path, weights_only=True, map_location="cpu")
    check(
        (rec["layer"], rec["rank"], rec["mode"], rec["position"], rec["gated"])
        == (4, rank, role, 15, False),
        "raw identity",
    )
    return rec["values"], list(rec["slots"])


def normalize_layer2(groups, cap, rank):
    for i in (5, 6, 7, 8):
        joint = i in (6, 7)
        st = view_at(groups[i], 15)["states"]
        detail = st["layer2_joint_recurrent" if joint else "layer2_serial_recurrent"]
        p = (
            cap
            / f"rec15-layer2-control-rank{rank}{'.r4d' if joint else ''}{'.repeat' if i >= 7 else ''}.pt"
        )
        rec = torch.load(p, weights_only=True, map_location="cpu")
        slot = detail.pop("slot")
        check(
            slot > 0
            and tuple(rec["slots"]) == (slot,)
            and rec["rank"] == rank
            and rec["layer"] == 2
            and all(digest(rec["values"][k]) == v for k, v in detail.items()),
            "prior live slot binding",
        )


def assess(root, role, *, joint=False):
    if joint and role != "control":
        raise ValueError("joint trial requires target")
    cap = root / "capture" / role
    old = root.parent / ("ie026-q38-l4conv-recheck-cFyswFTB-" + role)
    prior = old / "capture" / role
    mf = root / "target/inputs.sha256"
    stream = json.loads((root / "restored-stream.json").read_text())
    check(
        checksum(mf)
        == (
            "2ca7f3411941b8d56dce03f870b5467fc121f976b40dbcc23ae4c09dced3eddd"
            if joint
            else MANIFEST[role]
        )
        and (root / "exit-status.txt").read_text().strip() == "0"
        and not (root / "watchdog-stop").exists()
        and stream["done"]
        and stream["finish_events"] == 1
        and stream["content_chunks"] > 0,
        "manifest/exit/restoration",
    )
    for line in mf.read_text().splitlines():
        h, p = line.split("  ", 1)
        check(checksum(Path(p)) == h, "source drift")
    wires = read(root / f"{role}.json")
    orig = read(old / f"{role}.json")
    if role == "control":
        check(
            len(wires) == len(orig) == 16
            and wires[:7] + wires[9:] == orig[:7] + orig[9:]
            and wires[7] == wires[8]
            and wires[7]["exact"] is True
            and wires[7]["arm"] == "apply",
            "wire controls or repeats",
        )
    else:
        check(wires == orig, "frozen verifier wire")
    p = Path(__file__).with_name("qwen38-pos15-layer4-conv-contract.json")
    check(
        checksum(p)
        == "93184f633fdd360b900ef4a99d5adf56f7b53e2814b7e38658fff54941790309",
        "contract",
    )
    refs = json.loads(p.read_text())
    if joint:
        conv_root = root.parent / "ie026-q38-l4-convlive-control-6e5bdc72"
        assess(conv_root, "control")
        rec_file = Path(__file__).with_name(
            "qwen38-pos15-layer4-recurrence-contract.json"
        )
        check(
            checksum(rec_file)
            == "e98d62cc033916b12daeccd88a80ed66176689c57a9136d4580d440cade19ea6",
            "frozen recurrence contract",
        )
        rec = json.loads(rec_file.read_bytes())
    result = []
    for rank in (0, 1):
        get = lambda where, name: read(where / f"{name}{rank}.jsonl")
        frames = get(cap, "layer4-rank")
        oldframes = get(prior, "layer4-rank")
        check(
            len(frames) == (2 if role == "control" else 1) and frames[0] == frames[-1],
            "frame repeat",
        )
        frame = frames[0]
        rows = frame["rows"]
        check(get(cap, "layer1-rank") == get(prior, "layer1-rank"), "upstream layer1")
        if joint:
            conv_frame = get(conv_root / "capture/control", "layer4-rank")[0]
            for key in (
                "input",
                "qkvz",
                "ba",
                "conv_current",
                "convolution_operands",
                "convolution",
                "convolution_split",
            ):
                check(
                    rows[key] == conv_frame["rows"][key],
                    "convolution-only precursor " + key,
                )
        for kind in ("rank", "layers-rank", "gdn0-rank"):
            a = partition(get(cap, kind))
            b = partition(get(prior, kind))
            if role == "mtp":
                if kind == "gdn0-rank":
                    st = view_at(a[0], 15)["states"]
                    entry = st.pop("layer4_verifier_entry")
                    exit_ = st.pop("layer4_verifier_exit")
                check(a == b, "frozen verifier " + kind)
                continue
            if kind == "gdn0-rank":
                for groups, c in ((a, cap), (b, prior)):
                    normalize_layer2(groups, c, rank)
                for i in (6, 7):
                    st = view_at(a[i], 15)["states"]
                    added = st.pop(
                        "layer4_joint_recurrent" if joint else "layer4_serial_recurrent"
                    )
                    if joint:
                        oracle = rec[rank]["verifier"]
                        marker = st.pop("position15_recurrent_layer4")
                        check(
                            marker
                            == dict(
                                rank=rank,
                                joint=True,
                                entry=oracle["entry_state"],
                                next=oracle["next_state"],
                                output=oracle["output"],
                            ),
                            "joint intervention readback",
                        )
                        check(
                            (
                                added["entry_state"],
                                added["next_state"],
                                added["native_output"],
                            )
                            == (
                                oracle["entry_state"],
                                oracle["next_state"],
                                oracle["output"],
                            ),
                            "joint raw vs frozen verifier",
                        )

                    f = st["family_pos15"].pop("4")
                    v, slots = raw(
                        cap
                        / f"rec15-layer4-control-rank{rank}.r4d{'.repeat' if i == 7 else ''}.pt",
                        rank,
                        role,
                    )
                    check(
                        slots == [added.pop("slot")]
                        and slots[0] > 0
                        and all(
                            digest(v[k]) == expected for k, expected in added.items()
                        ),
                        "serial raw slot/values",
                    )
                    check(
                        f
                        == dict(
                            rank=rank,
                            applied=True,
                            target_inputs_exact=True,
                            verifier_inputs_exact=True,
                            output=refs[f"mtp-{rank}-4"]["output"],
                            next_state=refs[f"control-{rank}-4"]["serial_next"],
                        ),
                        "convolution guard",
                    )
                    check(
                        digest(v["packed"]) == f["output"]
                        and digest(v["entry_state"])
                        == frame["states"]["effective_entry"]
                        and digest(v["native_output"]) == rows["core"][0][0],
                        "serial consumer",
                    )
                    words = {k: digest(x) for k, x in v.items()}
                    if i == 6:
                        repeat = words
                    else:
                        check(repeat == words, "raw repeat")
            check(
                len(a) == len(b) == 14
                and a[:6] + a[8:] == b[:6] + b[8:]
                and a[6] == a[7]
                and a[6][:2] == b[6][:2],
                "matched controls and ordinal " + kind,
            )
            if kind == "gdn0-rank":
                check(view_at(a[6], 15) == view_at(b[6], 15), "upstream GDN frame")
            if kind == "layers-rank":
                u, w = view_at(a[6], 15), view_at(b[6], 15)
                check(
                    u["embedding"] == w["embedding"]
                    and all(
                        u["layers"][str(j)] == w["layers"][str(j)] for j in range(4)
                    ),
                    "upstream layers",
                )
        if role == "mtp":
            check(frames == oldframes, "verifier layer4 drift")
            v, slots = raw(cap / f"rec15-layer4-mtp-rank{rank}.pt", rank, role)
            check(
                len(slots) == len(set(slots)) == 4
                and min(slots) > 0
                and entry
                == dict(
                    slot=slots[0],
                    accepted=1,
                    offset=1,
                    packet=digest(v["packet_entry"]),
                    qkv=[digest(v[k][1]) for k in ("q", "k", "v")],
                    a=digest(v["a"]),
                    b=digest(v["b"]),
                )
                and exit_
                == dict(
                    slots=slots,
                    effective=digest(v["entry_state"]),
                    next=digest(v["next_state"]),
                    core=digest(v["native_output"][1]),
                ),
                "verifier slot/values",
            )
            check(
                entry["qkv"] == [x[0] for x in rows["convolution_split"]]
                and exit_["core"] == rows["core"][0][0]
                and exit_["effective"] == frame["states"]["effective_entry"],
                "verifier consumer",
            )
        else:
            for k in ("input", "qkvz", "ba", "conv_current", "convolution_operands"):
                check(rows[k] == oldframes[0]["rows"][k], "layer4 pre-convolution " + k)
        result.append(
            dict(
                rank=rank,
                role=role,
                entry=digest(v["entry_state"]),
                next=digest(v["next_state"]),
                output=digest(
                    v["native_output"] if role == "control" else v["native_output"][1]
                ),
            )
        )
    check(
        len(list(cap.glob("rec15-layer4-*.pt"))) == (4 if role == "control" else 2),
        "new files",
    )
    return result


def compare_joint_boundary(root, verifier):
    """Locate the first remaining difference after both worker histories pass."""
    from assess_qwen38_attention_trace import focal_value
    from assess_qwen38_family_conv import row_record

    candidate = assess(root, "control", joint=True)
    reference = assess(verifier, "mtp")
    for a, b in zip(candidate, reference, strict=True):
        rank = a["rank"]
        check(b["rank"] == rank, "rank mismatch")
        name = f"layers-rank{rank}.jsonl"
        left = view_at(
            partition(read(root / "capture/control" / name))[6], 15
        )
        right = view_at(read(verifier / "capture/mtp" / name), 15)
        li, ri = (frame["positions"].index(15) for frame in (left, right))
        expected = {str(i) for i in range(64)}
        check(
            all(frame["rank"] == rank and set(frame["layers"]) == expected
                for frame in (left, right))
            and focal_value(left["embedding"], li) == focal_value(right["embedding"], ri),
            "decoder witness identity",
        )
        unequal = [
            i for i in range(64)
            if focal_value(left["layers"][str(i)], li)
            != focal_value(right["layers"][str(i)], ri)
        ]
        control5 = row_record(root, "control", 5, rank)
        verifier5 = row_record(verifier, "mtp", 5, rank)
        a.update(
            unequal_layers=unequal,
            first_unequal_layer=unequal[0] if unequal else None,
            layer5_convolution_exact={
                key: control5[key] == verifier5[key]
                for key in ("current", "history", "weight", "output_parts")
            },
        )
    return candidate


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=["control", "mtp"])
    p.add_argument("root", type=Path)
    p.add_argument("--joint", action="store_true")
    p.add_argument("--compare-verifier", type=Path)
    a = p.parse_args()
    if a.compare_verifier is not None:
        if a.role != "control" or not a.joint:
            p.error("--compare-verifier requires control --joint")
        result = compare_joint_boundary(a.root.resolve(), a.compare_verifier.resolve())
    else:
        result = assess(a.root.resolve(), a.role, joint=a.joint)
    print(json.dumps(result, indent=2))
