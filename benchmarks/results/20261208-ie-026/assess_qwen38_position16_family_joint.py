"""Grade a p16 causal discriminator without promoting future positions or complete-wire parity."""

import argparse, json
from pathlib import Path
from assess_qwen38_later_family_live import check
from assess_qwen38_position15 import read, partition, view_at
from assess_qwen38_conv_arithmetic import digest
import torch
from assess_qwen38_position16_side import grade as side_grade
from assess_qwen38_position16_family_capture import GDN, private
from stage_qwen38_position16_family_joint import build_contract
from prepare_qwen38_position15_window import checksum


def committed(events):
    out = {}
    for event, nxt in zip(events, events[1:]):
        limit = nxt["rows"][0]["position"]
        for row in event["rows"]:
            pos = row["position"]
            if pos < limit:
                check(pos not in out, "ambiguous committed position")
                out[pos] = row
    return out


def wire_panel(target, verifier):
    a, b = committed(target), committed(verifier)
    positions = sorted(a.keys() & b.keys())
    check(all(p in positions for p in (13, 14, 15, 16)), "missing committed anchors")
    divergences = {}
    history = []
    for p in positions:
        if a[p]["token"] != b[p]["token"]:
            break
        history.append(p)
        for k in ("logits_sha256", "hidden_sha256", "top_ids", "top_scores"):
            if a[p][k] != b[p][k]:
                divergences.setdefault(k, p)
    return dict(compared_same_token_positions=history, first_mismatch=divergences)


def bind_p15_slots(group, cap, rank, ordinal):
    st = view_at(group, 15)["states"]
    slots = {}
    for layer in GDN:
        if layer < 2:
            continue
        detail = st[f"layer{layer}_joint_recurrent"]
        path = (
            cap
            / f"rec15-layer{layer}-control-rank{rank}.r4d{'.repeat' if ordinal else ''}.pt"
        )
        private(path, 8 * 1024**2 + 65536)
        rec = torch.load(path, weights_only=True, map_location="cpu")
        slot = detail["slot"]
        check(
            (
                rec["mode"],
                rec["layer"],
                rec["position"],
                rec["rank"],
                rec["gated"],
                list(rec["slots"]),
            )
            == ("control", layer, 15, rank, False, [slot])
            and isinstance(slot, int)
            and slot > 0,
            "wrong per-request slot",
        )
        check(
            set(detail)
            == {
                "slot",
                "a",
                "b",
                "native_output",
                "packed",
                "next_state",
                "entry_state",
            }
            and all(
                digest(rec["values"][k]) == v for k, v in detail.items() if k != "slot"
            ),
            "wrong per-request operand or state",
        )
        slots[layer] = detail.pop("slot")
    return slots


def fullgrade(root, verifier, contract, manifest):
    root = root.resolve()
    s = root.parent
    old = s / "ie026-q38-p16-control-hQT5d3Pz"
    cap = root / "capture/control"
    prior = old / "capture/control"
    base_side = side_grade(old, "control")
    mtp = s / "ie026-q38-p16-mtp-Qp2hB9jL"
    mtpside = side_grade(mtp, "mtp")
    mf = root / "target/inputs.sha256"
    check(checksum(mf) == manifest, "sealed candidate manifest")
    for ln in mf.read_text().splitlines():
        h, p = ln.split("  ", 1)
        check(checksum(Path(p)) == h, "sealed source")
    stream = json.loads((root / "restored-stream.json").read_bytes())
    check(
        (root / "exit-status.txt").read_text().strip() == "0"
        and not (root / "watchdog-stop").exists()
        and stream["done"]
        and stream["finish_events"] == 1
        and stream["content_chunks"] > 0,
        "restoration",
    )
    wire, ref = read(root / "control.json"), read(old / "control.json")
    check(
        len(wire) == len(ref) == 16
        and wire[:7] + wire[9:] == ref[:7] + ref[9:]
        and wire[7] == wire[8]
        and wire[7]["arm"] == "apply"
        and wire[7]["exact"] is True,
        "original arm wires and apply repeats",
    )
    oldraw = {p.name for p in prior.glob("*.pt")}
    check({p.name for p in cap.glob("*.pt")} == oldraw, "frozen raw control inventory")
    for n in oldraw:
        private(cap / n, 8 * 1024**2 + 65536)
        check(
            checksum(cap / n) == checksum(prior / n), "frozen raw control changed " + n
        )
    check(
        {p.name for p in cap.glob("*.jsonl")}
        == {p.name for p in prior.glob("*.jsonl")}
        | {f"correction16-rank{r}.jsonl" for r in (0, 1)},
        "transcript inventory",
    )
    ledger = {}
    out = []
    for rank in (0, 1):

        def get(directory, name):
            return read(directory / f"{name}{rank}.jsonl")

        for typ in ("layer1-rank", "layer4-rank"):
            check(get(cap, typ) == get(prior, typ), "frozen p15 substage")
        p15_slots = {}
        for typ in ("rank", "layers-rank", "gdn0-rank"):
            aa = partition(get(cap, typ))
            bb = partition(get(prior, typ))
            if typ == "gdn0-rank":
                for ordinal in (0, 1):
                    p15_slots[ordinal] = bind_p15_slots(
                        aa[6 + ordinal], cap, rank, ordinal
                    )
                    bind_p15_slots(bb[6 + ordinal], prior, rank, ordinal)
            check(
                len(aa) == len(bb) == 14
                and aa[:6] + aa[8:] == bb[:6] + bb[8:]
                and aa[6] == aa[7],
                "frozen native control or repeat " + typ,
            )

            def before(g):
                if typ == "rank":
                    return [
                        x for x in g if all(row["position"] < 16 for row in x["rows"])
                    ]
                return [x for x in g if max(x["positions"]) < 16]

            check(
                before(aa[6]) == before(bb[6]) and len(before(aa[6])) >= 3,
                "frozen p14/15 candidate prefix " + typ,
            )
            if typ == "rank":
                livewire = wire_panel(
                    aa[6], partition(get(verifier / "capture/mtp", typ))[0]
                )
                check(
                    all(x >= 16 for x in livewire["first_mismatch"].values()),
                    "pre-p16 committed divergence",
                )
        corrections = get(cap, "correction16-rank")
        sides = get(cap, "position16-rank")
        check(len(corrections) == len(sides) == 2, "actual apply ordinal count")
        for ordinal, (evt, side) in enumerate(zip(corrections, sides, strict=True)):
            check(
                (evt["rank"], evt["role"], evt["position"]) == (rank, "control", 16)
                and (
                    side["rank"],
                    side["role"],
                    side["index"],
                    side["width"],
                    side["position"],
                )
                == (rank, "control", 0, 1, 16),
                "marked p16 owner",
            )
            check(
                side["embedding"] == base_side[rank]["embedding"]
                and side["state"]["pre"]["entry"]
                == base_side[rank]["state"]["pre"]["entry"]
                and side["conv"]["slot"] == side["state"]["pre"]["slots"][0]
                and side["state"]["pre"]["slots"] == side["state"]["post"]["slots"],
                "serial carry and slot",
            )
            st = evt["states"].copy()
            orders = st.pop("segment_admission")
            convs = st.pop("family_pos16", {})
            check(
                list(orders) == [str(l) for l in GDN], "all sites visited exactly once"
            )
            for layer in GDN:
                k = str(layer)
                z = orders[k]
                cr = contract[k][rank]["conv"]
                rr = contract[k][rank]["rec"]
                check(
                    z["rank"] == rank
                    and set(z["conv"]) == {"current", "weight", "history"}
                    and set(z["rec"]) == {"entry_state", "a", "b", "A_log", "dt_bias"},
                    "rank-local admission operands",
                )
                mismatches = [
                    key
                    for src, v in ((z["conv"], cr), (z["rec"], rr))
                    for key, val in src.items()
                    if val != v[key]
                ]
                check(z["mismatch"] == mismatches, "wrong local mismatch reasons")
                ledger[ordinal, rank, layer] = (
                    z["admitted"],
                    not mismatches,
                    z["blocked_by"],
                )
                if not z["admitted"]:
                    continue
                check(
                    convs.pop(k)
                    == dict(
                        rank=rank,
                        applied=True,
                        target_inputs_exact=True,
                        verifier_inputs_exact=True,
                        output=cr["verifier_output"],
                        next_state=cr["serial_next"],
                    ),
                    "admitted convolution readback",
                )
                mark = st.pop(f"position16_recurrent_layer{layer}")
                check(
                    mark
                    == dict(
                        rank=rank,
                        joint=True,
                        entry=rr["entry_state"],
                        next=rr["next_state"],
                        output=rr["output"],
                    ),
                    "admitted recurrence readback",
                )
                detail = st.pop(f"layer{layer}_joint_recurrent")
                slot = detail.pop("slot")
                check(
                    isinstance(slot, int)
                    and slot > 0
                    and (layer != 0 or side["state"]["pre"]["slots"] == [slot])
                    and detail
                    == dict(
                        packed=cr["verifier_output"],
                        a=rr["a"],
                        b=rr["b"],
                        entry_state=rr["entry_state"],
                        next_state=rr["next_state"],
                        native_output=rr["output"],
                    ),
                    "owned slot output and next state",
                )
                if layer in p15_slots[ordinal]:
                    check(
                        slot == p15_slots[ordinal][layer],
                        "p15–p16 owned slot continuity",
                    )
                if layer == 0:
                    check(
                        side["state"]["post"]["entry"] == rr["next_state"]
                        and side["rows"]["core"] == [rr["output"]],
                        "side consumer and owned live state",
                    )
            check(not convs and not st, "unadmitted site or unregistered mutation")
            check(set(side["layers"]) == set(map(str, range(64))), "all decoder layers")
            side["conv"].pop("slot")
            for state in side["state"].values():
                state.pop("slots")
        # 'slot' fields were removed only after each repeat's ownership was verified.
        check(
            corrections[0] == corrections[1] and sides[0] == sides[1],
            "marked numerical repeats",
        )
        unequal = [
            j
            for j in range(64)
            if sides[0]["layers"][str(j)] != mtpside[rank]["layers"][str(j)]
        ]
        out.append(
            dict(
                rank=rank,
                first_unequal_decoder=unequal[0] if unequal else None,
                unequal_decoder=unequal,
                committed=livewire,
            )
        )
    for ordinal in (0, 1):
        stopped = None
        for layer in GDN:
            local = [ledger[ordinal, r, layer] for r in (0, 1)]
            admitted = stopped is None and all(x[1] for x in local)
            check(
                all(x[0] == admitted and x[2] == stopped for x in local),
                "rank agreement or first-rejection fence",
            )
            if not admitted and stopped is None:
                stopped = str(layer)
    return dict(
        first_ineligible=stopped,
        decoder_and_wire=out,
        marked_target_digest=wire[7]["sha256"],
        passive_target_digest=ref[7]["sha256"],
        marked_verifier_digest=next(
            row["sha256"] for row in read(mtp / "mtp.json") if row["arm"] == "on"
        ),
        marked_wire_exact=(
            wire[7]["sha256"]
            == next(
                row["sha256"] for row in read(mtp / "mtp.json") if row["arm"] == "on"
            )
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "verifier", "native"):
        p.add_argument(name, type=Path)
    p.add_argument("manifest")
    a = p.parse_args()
    c = build_contract(a.verifier, json.loads(a.native.read_bytes()))
    print(json.dumps(fullgrade(a.target, a.verifier, c, a.manifest), indent=2))
