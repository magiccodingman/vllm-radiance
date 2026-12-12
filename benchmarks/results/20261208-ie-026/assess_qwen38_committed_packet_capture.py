"""Authenticate a single captured accepted-three packet per verifier site and rank."""

import argparse
import json
from pathlib import Path
import torch
from assess_qwen38_packet_rollover import bind, grade as original, partition, read, check, checksum, observer_span
from assess_qwen38_position16_family_capture import GDN, private, digest

MANIFEST = "61989f8bf0476a10a3d4e54296f93006c30b2dd23b623b5754deb2138b6f3af9"
PACKET = [17, 18, 19, 20]
LIMIT = 2 * 1024**2


def check_slots(rec, layer_zero_slots):
    # The sealed hooks compare this site's pre/post map before retaining any tensor.
    slots = rec["slots"]
    check(
        len(slots) == len(set(slots)) == 4
        and all(
            type(slot) is int and 0 < slot < rec["values"]["storage_shape"][0]
            for slot in slots
        )
        and (rec["layer"] != 0 or slots == layer_zero_slots)
        and rec["read_slot"] == slots[rec["accepted"] - 1]
        and rec["conv_slot"] == slots[0]
        and len(rec["post"]) == 4
        and all(len(bytes.fromhex(h)) == 32 for h in rec["post"]),
        "slot custody",
    )


def load_graded(root, receipt, start=17):
    packet = list(range(start, start + 4))
    accepted = {17: 3, 21: 4}[start]
    layer, rank = receipt["layer"], receipt["rank"]
    check(layer in GDN and rank in (0, 1), "unregistered descriptor")
    path = root.resolve() / "capture/mtp" / f"packet{packet[0]}-{packet[-1]}-layer{layer}-rank{rank}.pt"
    private(path, LIMIT)
    check(checksum(path) == receipt["sha256"], "packet file changed")
    rec = torch.load(path, weights_only=True, map_location="cpu")
    check(
        (rec["rank"], rec["layer"], rec["packet"], rec["accepted"], rec["cu"])
        == (rank, layer, packet, accepted, [0, 4]),
        "role or packet mismatch",
    )
    return rec


def bind_candidate(reference):
    peer = reference / "capture/mtp"
    bound = []
    span = observer_span(reference)
    for rank in (0, 1):
        (marked,) = partition(read(peer / f"rank{rank}.jsonl"))
        bound.append(bind(read(peer / f"rollover-rank{rank}.jsonl"), marked, rank, "mtp", span))
    return bound


def grade(root, reference=None, capture_manifest=None, start=17):
    packet = list(range(start, start + 4))
    accepted, step = {17: (3, 2), 21: (4, 3)}[start]
    check(start == 17 or reference is not None, "later packet requires a sealed reference")
    root = root.resolve()
    check((reference is None) == (capture_manifest is None), "paired capture provenance")
    old = reference or root.parent / "ie026-q38-packet1720-mtp-G8kx27VZ"
    bound = original(old, "mtp") if reference is None else bind_candidate(old)
    span = observer_span(old)
    observed = [p for p in packet if p <= span[1] + 1]
    check(observer_span(root) == span, "capture and reference coverage differ")
    mf = root / "target/inputs.sha256"
    check(checksum(mf) == (capture_manifest or MANIFEST), "unsealed source")
    for line in mf.read_text().splitlines():
        h, p = line.split("  ", 1)
        check(checksum(Path(p)) == h, "source drift")
    stream = json.loads((root / "restored-stream.json").read_text())
    check(
        (root / "exit-status.txt").read_text().strip() == "0"
        and not (root / "watchdog-stop").exists()
        and stream["done"]
        and stream["finish_events"] == 1
        and stream["content_chunks"] > 0,
        "recovery",
    )
    cap, prior = root / "capture/mtp", old / "capture/mtp"
    check(read(root / "mtp.json") == read(old / "mtp.json"), "full wires")
    names = {f"packet{packet[0]}-{packet[-1]}-layer{l}-rank{r}.pt" for l in GDN for r in (0, 1)}
    for pattern, extra in (("*.pt", names), ("*.jsonl", set())):
        check(
            {p.name for p in cap.glob(pattern)}
            == {p.name for p in prior.glob(pattern)} | extra,
            "capture inventory",
        )
    for p in prior.glob("*.jsonl"):
        check(read(cap / p.name) == read(p), "frozen transcript " + p.name)
    for name in names:
        private(cap / name, LIMIT)
    total = sum((cap / n).stat().st_size for n in names)
    check(total <= 96 * LIMIT, "aggregate cap")
    cells = []
    for rank, (committed, _, transitions) in enumerate(bound):
        (frame,) = [
            f
            for f in read(prior / f"rollover-rank{rank}.jsonl")
            if f["packet"] == packet
        ]
        check(frame["indices"] == list(range(len(observed))), "captured packet offsets")
        check(
            all(
                (committed[p]["step"], committed[p]["offset"], committed[p]["accepted"])
                == (step, i, accepted)
                for i, p in enumerate(observed)
            ),
            "commitment",
        )
        check(
            any(
                t["from_pos"] == 20 and t["to_pos"] == 21 and t["matched_state"]
                for t in transitions
            ),
            "layer-zero successor ownership",
        )
        if start == 21:
            (wire,) = partition(read(prior / f"rank{rank}.jsonl"))
            check(
                [row["position"] for row in wire[step]["rows"]] == packet
                and wire[step+1]["rows"][0]["position"] == packet[-1] + 1,
                "full four-row commitment requires the following scheduler step",
            )
        for l in GDN:
            p = cap / f"packet{packet[0]}-{packet[-1]}-layer{l}-rank{rank}.pt"
            cell = dict(layer=l, rank=rank, sha256=checksum(p))
            rec = load_graded(root, cell, start)
            v, slots = rec["values"], rec["slots"]
            check_slots(rec, frame["state"]["pre"]["slots"])
            shape = dict(
                mixed=(4, 5120),
                weight=(5120, 4),
                history=(5120, 3),
                packet_entry=(24, 128, 128),
                q=(4, 8, 128),
                k=(4, 8, 128),
                v=(4, 24, 128),
                native_output=(4, 24, 128),
                a=(4, 24),
                b=(4, 24),
                A_log=(24,),
                dt_bias=(24,),
            )
            check(
                all(tuple(v[k].shape) == s for k, s in shape.items())
                and v["packet_entry"].dtype == torch.float32
                and all(
                    v[k].dtype == torch.bfloat16
                    for k in (
                        "mixed",
                        "history",
                        "weight",
                        "q",
                        "k",
                        "v",
                        "native_output",
                    )
                ),
                "tensor descriptor",
            )
            check(
                tuple(v["storage_shape"][1:]) == (5120, 6)
                and max(slots) < v["storage_shape"][0]
                and len(v["storage_strides"]) == 3
                and len(v["mixed_strides"]) == 2,
                "native layout",
            )
            if l == 0:
                check(rec["post"] == frame["state"]["post"]["digests"], "layer-zero post state")
                history = v["history"]
                for i, pos in enumerate(observed):
                    row = committed[pos]
                    check(
                        (row["entry"], row["next"])
                        == (
                            digest(v["packet_entry"]) if i == 0 else rec["post"][i - 1],
                            rec["post"][i],
                        ),
                        "state",
                    )
                    check(
                        row["conv"]
                        == dict(
                            history=digest(history),
                            current=digest(v["mixed"][i]),
                            weight=digest(v["weight"]),
                        ),
                        "logical convolution",
                    )
                    check(
                        row["rows"]["convolution_split"]
                        == [digest(v[k][i]) for k in ("q", "k", "v")]
                        and row["rows"]["core"][0] == digest(v["native_output"][i]),
                        "native steps",
                    )
                    history = torch.cat((history[:, 1:], v["mixed"][i, :, None]), dim=1)
            cells.append(cell)
    return dict(packet=packet, accepted=accepted, raw_bytes=total, cells=cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--capture-manifest")
    parser.add_argument("--start", type=int, choices=(17, 21), default=17)
    print(json.dumps(grade(**vars(parser.parse_args())), indent=2))
