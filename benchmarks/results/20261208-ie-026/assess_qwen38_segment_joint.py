"""Verify segment admission, request-owned state, downstream decoder trace, and frozen controls."""

import argparse
import json
from pathlib import Path
import torch
from assess_qwen38_later_family_live import assess, check, normalize_layer2, raw
from assess_qwen38_conv_arithmetic import digest
from assess_qwen38_position15 import read, partition, view_at
from assess_qwen38_attention_trace import focal_value
from prepare_qwen38_position15_window import checksum
from stage_qwen38_gdn_segment_joint import build_contract


def grade(root, packet, contract, manifest, *, extra=()):
    root = root.resolve()
    old = root.parent / "ie026-q38-l4-joint-n2R9sP4w"
    assess(old, "control", joint=True)
    cap = root / "capture/control"
    prev = old / "capture/control"
    mf = root / "target/inputs.sha256"
    check(checksum(mf) == manifest, "unexpected segment manifest")
    for line in mf.read_text().splitlines():
        h, p = line.split("  ", 1)
        check(checksum(Path(p)) == h, "segment source")
    stream = json.loads((root / "restored-stream.json").read_text())
    check(
        (root / "exit-status.txt").read_text().strip() == "0"
        and not (root / "watchdog-stop").exists()
        and stream["done"]
        and stream["finish_events"] == 1
        and stream["content_chunks"] > 0,
        "terminal restoration",
    )
    wire = read(root / "control.json")
    frozen = read(old / "control.json")
    check(
        len(wire) == len(frozen) == 16
        and wire[:7] + wire[9:] == frozen[:7] + frozen[9:]
        and wire[7] == wire[8]
        and wire[7]["arm"] == "apply"
        and wire[7]["exact"] is True,
        "wire arms",
    )
    from stage_qwen38_gdn_segment_packet import (
        FIRST_COHORT,
        MIDDLE_COHORT,
        FINAL_COHORT,
    )

    middle = tuple(extra) == MIDDLE_COHORT
    final = tuple(extra) == FINAL_COHORT
    inherited = (
        (*FIRST_COHORT, *MIDDLE_COHORT) if final else FIRST_COHORT if middle else ()
    )
    sites = (5, 6, *inherited, *extra)
    if extra:
        from stage_qwen38_gdn_cohort_joint import PREDECESSOR, PREVIOUS_MANIFEST

        total = 0
        for layer in extra:
            for pattern, max_size in (
                (f"rec15-layer{layer}-*.pt", 8 * 1024**2 + 65536),
                (f"conv-l{layer}-*.pt", 1024**2),
            ):
                selected = list(cap.glob(pattern))
                check(len(selected) <= 4, "unexpected target cohort raw count")
                for artifact in selected:
                    size = artifact.stat().st_size
                    check(
                        artifact.is_file()
                        and not artifact.is_symlink()
                        and not artifact.stat().st_mode & 0o077
                        and 0 < size < max_size,
                        "unexpected private cohort raw",
                    )
                    total += size
        check(total <= len(extra) * 16 * 1024**2, "target cohort raw aggregate bound")
        c5 = root.parent / "ie026-q38-gdn56-campaign-5eclZvgo/contract.json"
        check(
            checksum(c5)
            == "f80b9f048eabdc274776a90afac841e47a922cb7c75f8212f04a18bcd5e2772a",
            "inherited contract",
        )
        original = json.loads(c5.read_bytes())
        predecessor = root.parent / PREDECESSOR
        grade(
            predecessor,
            root.parent / "ie026-q38-gdn56-packet-6JPp7qmS",
            original,
            PREVIOUS_MANIFEST,
        )
        if middle or final:
            from stage_qwen38_gdn_cohort_joint import (
                MIDDLE_PREDECESSOR,
                MIDDLE_PREVIOUS_MANIFEST,
            )

            sixfile = (
                root.parent / "ie026-q38-gdn-cohort-campaign-3kCVD3bd/contract.json"
            )
            check(
                checksum(sixfile)
                == "63ef819ae224b1515c6e41e15872b19a9456add2ba4c3a6a5599a60313c062df",
                "six-site reference custody",
            )
            six = json.loads(sixfile.read_bytes())
            predecessor = root.parent / MIDDLE_PREDECESSOR
            grade(
                predecessor,
                root.parent / "ie026-q38-gdn-cohort-packet-uSr4bA9d",
                six,
                MIDDLE_PREVIOUS_MANIFEST,
                extra=FIRST_COHORT,
            )
            original = {**original, **six}
        if final:
            from stage_qwen38_gdn_cohort_joint import require_middle, FINAL_PREDECESSOR

            original = {**original, **require_middle(root.parent)}
            predecessor = root.parent / FINAL_PREDECESSOR
        contract = {**original, **contract}
    verdict = {}
    result = []
    for rank in (0, 1):

        def records(base, kind):
            return read(base / f"{kind}{rank}.jsonl")

        for kind in ("layer1-rank", "layer4-rank"):
            check(records(cap, kind) == records(prev, kind), "frozen layer frame")
        for kind in ("rank", "layers-rank", "gdn0-rank"):
            a = partition(records(cap, kind))
            b = partition(records(prev, kind))
            if kind == "gdn0-rank":
                for groups, directory in ((a, cap), (b, prev)):
                    normalize_layer2(groups, directory, rank)
                    for i in (6, 7):
                        st = view_at(groups[i], 15)["states"]
                        detail = st["layer4_joint_recurrent"]
                        vals, slots = raw(
                            directory
                            / f"rec15-layer4-control-rank{rank}.r4d{'.repeat' if i == 7 else ''}.pt",
                            rank,
                            "control",
                        )
                        check(
                            slots == [detail.pop("slot")]
                            and min(slots) > 0
                            and all(digest(vals[k]) == w for k, w in detail.items()),
                            "retained L4 custody",
                        )
                for i in (6, 7):
                    st = view_at(a[i], 15)["states"]
                    adm = st.pop("segment_admission")
                    check(list(adm) == list(map(str, sites)), "declared site inventory")
                    for layer in sites:
                        key = str(layer)
                        ref = contract[key][rank]
                        row = adm[key]
                        check(
                            set(row["conv"]) == {"current", "history", "weight"}
                            and set(row["rec"])
                            == {"entry_state", "a", "b", "A_log", "dt_bias"}
                            and row["rank"] == rank,
                            "site preflight",
                        )
                        mismatch = [
                            k
                            for kind2 in ("conv", "rec")
                            for k, v in row[kind2].items()
                            if v != ref[kind2][k]
                        ]
                        check(
                            mismatch == row["mismatch"], "incorrect mismatch diagnosis"
                        )
                        if layer in (*inherited, *extra):
                            blocking = next(
                                (
                                    str(k)
                                    for k in sites
                                    if k < layer and not verdict[rank, k, i][0]
                                ),
                                None,
                            )
                            check(
                                "blocked_by" in row and row["blocked_by"] == blocking,
                                "causal admission fence",
                            )
                        else:
                            blocking = None
                        verdict[rank, layer, i] = (
                            row["admitted"],
                            not mismatch and blocking is None,
                        )
                        f = (
                            cap
                            / f"rec15-layer{layer}-control-rank{rank}.r4d{'.repeat' if i == 7 else ''}.pt"
                        )
                        if not row["admitted"]:
                            check(
                                layer != 5
                                and not f.exists()
                                and key not in st["family_pos15"]
                                and f"position15_recurrent_layer{layer}" not in st
                                and f"layer{layer}_joint_recurrent" not in st,
                                "unadmitted intervention",
                            )
                            continue
                        check(not mismatch, "admitted conflicting local operands")
                        conv = st["family_pos15"].pop(key)
                        check(
                            conv
                            == dict(
                                rank=rank,
                                applied=True,
                                target_inputs_exact=True,
                                verifier_inputs_exact=True,
                                output=ref["conv"]["verifier_output"],
                                next_state=ref["conv"]["serial_next"],
                            ),
                            "segment convolution marker",
                        )
                        oracle = ref["rec"]
                        check(
                            st.pop(f"position15_recurrent_layer{layer}")
                            == dict(
                                rank=rank,
                                joint=True,
                                entry=oracle["entry_state"],
                                next=oracle["next_state"],
                                output=oracle["output"],
                            ),
                            "segment recurrent marker",
                        )
                        detail = st.pop(f"layer{layer}_joint_recurrent")
                        check(
                            not f.is_symlink()
                            and not f.stat().st_mode & 0o077
                            and 0 < f.stat().st_size < 8 * 1024**2 + 65536,
                            "private span",
                        )
                        rec = torch.load(f, weights_only=True, map_location="cpu")
                        slot = detail.pop("slot")
                        v = rec["values"]
                        check(
                            (
                                rec["mode"],
                                rec["layer"],
                                rec["rank"],
                                rec["position"],
                                rec["gated"],
                                list(rec["slots"]),
                            )
                            == ("control", layer, rank, 15, False, [slot])
                            and slot > 0
                            and all(digest(v[k]) == w for k, w in detail.items()),
                            "owned slot or receipt",
                        )
                        check(
                            digest(v["packed"]) == conv["output"]
                            and all(
                                digest(
                                    v[k].float() if k in ("A_log", "dt_bias") else v[k]
                                )
                                == oracle[k]
                                for k in (
                                    "entry_state",
                                    "next_state",
                                    "a",
                                    "b",
                                    "A_log",
                                    "dt_bias",
                                )
                            )
                            and digest(v["native_output"]) == oracle["output"],
                            "raw packet contract",
                        )
                    check(
                        view_at(a[i], 15) == view_at(b[i], 15), "earlier GDN receipts"
                    )
            check(
                len(a) == len(b) == 14
                and a[:6] + a[8:] == b[:6] + b[8:]
                and a[6] == a[7]
                and a[6][:2] == b[6][:2],
                "request chronology " + kind,
            )
            if kind == "layers-rank":
                x = view_at(a[6], 15)
                y = view_at(b[6], 15)
                check(
                    x["embedding"] == y["embedding"]
                    and all(
                        x["layers"][str(j)] == y["layers"][str(j)] for j in range(5)
                    ),
                    "frozen decoder through layer4",
                )
                if extra:
                    frozen = view_at(
                        partition(records(predecessor / "capture/control", kind))[6], 15
                    )
                    check(
                        all(
                            x["layers"][str(j)] == frozen["layers"][str(j)]
                            for j in range(min(extra))
                        ),
                        "frozen predecessor layers before cohort",
                    )
                other = view_at(records(packet / "capture/mtp", kind), 15)
                different = [
                    j
                    for j in range(64)
                    if focal_value(x["layers"][str(j)], x["positions"].index(15))
                    != focal_value(
                        other["layers"][str(j)], other["positions"].index(15)
                    )
                ]
                result.append(
                    dict(
                        rank=rank,
                        first_unequal=different[0] if different else None,
                        unequal_layers=different,
                    )
                )
    for layer in sites:
        for i in (6, 7):
            admitted = all(verdict[r, layer, i][1] for r in (0, 1))
            check(
                all(
                    verdict[r, layer, i] == verdict[r, layer, 6]
                    and verdict[r, layer, i][0] == admitted
                    for r in (0, 1)
                ),
                "TP disagreement or unstable eligibility",
            )
        check(
            len(list(cap.glob(f"rec15-layer{layer}-*.pt"))) == (4 if admitted else 0),
            "segment raw inventory",
        )
    if extra:
        return dict(
            decoder=result,
            admitted={j: verdict[0, j, 6][0] for j in sites},
            wire=wire[7]["sha256"],
        )
    return dict(
        decoder=result, layer6_admitted=verdict[0, 6, 6][0], wire=wire[7]["sha256"]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "packet", "conv_json", "rec_json"):
        p.add_argument(name, type=Path)
    p.add_argument("manifest")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--next-cohort", action="store_true")
    group.add_argument("--middle-cohort", action="store_true")
    group.add_argument("--final-cohort", action="store_true")
    a = p.parse_args()
    from assess_qwen38_gdn_segment_packet import COHORT_SHA, NEXT, MIDDLE_SHA, FINAL_SHA
    from stage_qwen38_gdn_segment_packet import MIDDLE_COHORT, FINAL_COHORT

    extra = (
        FINAL_COHORT
        if a.final_cohort
        else MIDDLE_COHORT
        if a.middle_cohort
        else NEXT
        if a.next_cohort
        else ()
    )
    c = build_contract(
        a.packet,
        json.loads(a.conv_json.read_bytes()),
        json.loads(a.rec_json.read_bytes()),
        extra=extra,
        manifest=FINAL_SHA
        if a.final_cohort
        else MIDDLE_SHA
        if a.middle_cohort
        else COHORT_SHA
        if extra
        else None,
    )
    print(json.dumps(grade(a.root, a.packet, c, a.manifest, extra=extra), indent=2))
