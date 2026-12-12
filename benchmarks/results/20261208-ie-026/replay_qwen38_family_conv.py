"""Reuse installed native convolution replay and compare both paths on each authentic operand."""

import argparse, json
from pathlib import Path
import torch
from assess_qwen38_family_conv import load, qualify
from replay_qwen38_conv_native import replay


def run(target, verifier, rank, layer4_contract=None):
    layers = (1, 2)
    if layer4_contract is not None:
        from assess_qwen38_later_conv import compare

        compare(target, verifier, layer4_contract)
        layers = (4, 5)
    else:
        for root, role in ((target, "control"), (verifier, "mtp")):
            qualify(root, role)
    torch.cuda.set_device(rank)
    result = []
    for layer in layers:
        a, q = load(target, "control", layer, rank)
        b, v = load(verifier, "mtp", layer, rank)
        left, right = torch.cat(q), torch.cat(v)
        if not torch.equal(replay(a, q, "control"), left) or not torch.equal(
            replay(b, v, "mtp"), right
        ):
            raise ValueError("native replay missed captured output")
        same = all(torch.equal(a[k], b[k]) for k in ("current", "history", "weight"))
        # Retain the observed native layout for each call, substituting only operand values.
        for origin, x, parts in (("target", a, q), ("verifier", b, v)):
            operands = {k: x[k] for k in ("current", "history", "weight", "bias")}
            serial = replay(dict(a, **operands), parts, "control")
            batched = replay(dict(b, **operands), parts, "mtp")
            narrow = replay(dict(a, **operands), parts, "control", single_row_r4d=True)
            result.append(
                {
                    "layer": layer,
                    "rank": rank,
                    "operand_source": origin,
                    "native_cross_role_inputs_equal": same,
                    "stock_vs_verifier_differing_words": int(
                        (serial.view(torch.int16) != batched.view(torch.int16)).sum()
                    ),
                    "single_row_r4d_vs_verifier_differing_words": int(
                        (narrow.view(torch.int16) != batched.view(torch.int16)).sum()
                    ),
                }
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("mtp", type=Path)
    p.add_argument("rank", choices=(0, 1), type=int)
    p.add_argument("--layer4-contract", type=Path)
    a = p.parse_args()
    print(json.dumps(run(a.control, a.mtp, a.rank, a.layer4_contract), indent=2))


def replay_segment_convolution(packet_root, joint_root, *, extra=(), manifest=None):
    """Use authentic serial geometry and the frozen verifier's two adjacent layer operands."""
    from assess_qwen38_gdn_segment_packet import grade
    from assess_qwen38_later_family_live import assess
    from assess_qwen38_conv_arithmetic import digest

    grade(packet_root, extra=extra, manifest=manifest) if extra else grade(packet_root)
    assess(joint_root, "control", joint=True)
    out = []
    for rank in (0, 1):
        torch.cuda.set_device(rank)
        layout, prior_parts = load(joint_root, "control", 5, rank)
        for layer in extra or (5, 6):
            entry, parts = load(packet_root, "mtp", layer, rank)
            serial = dict(
                layout,
                **{k: entry[k] for k in ("current", "history", "weight", "bias")},
            )
            expected = torch.cat(parts)
            verifier = replay(entry, parts, "mtp")
            stock, ss = replay(serial, parts, "control", capture_state=True)
            one, cs = replay(
                serial, parts, "control", single_row_r4d=True, capture_state=True
            )
            shifted = torch.cat(
                (entry["history"][:, 1:], entry["current"][:, None]), dim=1
            )
            if any(
                digest(a) != digest(b)
                for a, b in (
                    (verifier, expected),
                    (one, expected),
                    (cs, shifted),
                    (ss, shifted),
                )
            ):
                raise ValueError("convolution replay, narrow output or state mismatch")
            if layer == 5 and (
                any(
                    digest(layout[k]) != digest(entry[k])
                    for k in ("current", "history", "weight")
                )
                or digest(stock) != digest(torch.cat(prior_parts))
            ):
                raise ValueError("prior aligned target not reproduced")
            out.append(
                dict(
                    layer=layer,
                    rank=rank,
                    current=digest(entry["current"]),
                    history=digest(entry["history"]),
                    weight=digest(entry["weight"]),
                    stock_output=digest(stock),
                    verifier_output=digest(verifier),
                    single_row_output=digest(one),
                    serial_next=digest(shifted),
                    strides=list(layout["storage_strides"]),
                    bias=None,
                )
            )
    return out


def replay_position16_family(packet_root, joint_root, serial_root):
    """Replay row 2 from each sealed native position-16 packet."""
    from assess_qwen38_conv_arithmetic import digest
    from assess_qwen38_later_family_live import assess
    from assess_qwen38_position16_family_capture import grade, load_graded
    from assess_qwen38_position16_side import grade as grade_side
    from replay_qwen38_pos15_packet import replay_verifier

    cells = grade(packet_root)
    assess(joint_root, "control", joint=True)
    serial_side = grade_side(serial_root, "control")
    templates = [load(joint_root, "control", 5, rank)[0] for rank in (0, 1)]
    result = []
    for cell in cells:
        rank, layer = cell["rank"], cell["layer"]
        live, packet = load_graded(packet_root, cell, start)
        entry = live["entry"]
        packed, pool = replay_verifier(packet, rank, verify_row=2)
        if (
            digest(pool[2]) != cell["entry_state"]
            or digest(pool[3]) != cell["next_state"]
            or digest(packed[2]) != cell["core"]
        ):
            raise ValueError("later recurrence state did not reproduce the observed slot")
        parts = [packet["values"][key][2].reshape(-1) for key in ("q", "k", "v")]
        expected = torch.cat(parts)
        serial = dict(
            templates[rank],
            **{key: entry[key] for key in ("current", "history", "weight", "bias")},
        )
        verifier = replay(entry, parts, "mtp")
        stock, stock_state = replay(serial, parts, "control", capture_state=True)
        compact, compact_state = replay(
            serial, parts, "control", single_row_r4d=True, capture_state=True
        )
        next_window = torch.cat((entry["history"][:, 1:], entry["current"][:, None]), 1)
        if any(
            digest(a) != digest(b)
            for a, b in (
                (verifier, expected),
                (compact, expected),
                (stock_state, next_window),
                (compact_state, next_window),
            )
        ):
            raise ValueError("later convolution replay or state shift differs")
        if layer == 0:
            side = serial_side[rank]
            if (
                any(digest(entry[key]) != side["conv"][key]
                    for key in ("current", "history", "weight"))
                or [digest(x) for x in stock.split((1024, 1024, 3072))]
                != side["rows"]["convolution_split"]
            ):
                raise ValueError("layer-zero replay missed the live serial witness")
        result.append(
            dict(
                rank=rank,
                layer=layer,
                position=16,
                stock_differing_words=int(
                    (stock.view(torch.int16) != expected.view(torch.int16)).sum()
                ),
                current=digest(entry["current"]),
                history=digest(entry["history"]),
                weight=digest(entry["weight"]),
                stock_output=digest(stock),
                verifier_output=digest(verifier),
                compact_output=digest(compact),
                serial_next=digest(next_window),
                recurrence_entry=cell["entry_state"],
                recurrence_next=cell["next_state"],
                recurrence_output=cell["core"],
            )
        )
    return result


def replay_committed_band(packet_root, joint_root, reference=None, capture_manifest=None, start=17):
    """Compare compact GDN against each row of the admitted second packet."""
    from assess_qwen38_committed_packet_capture import grade, load_graded
    from assess_qwen38_conv_arithmetic import digest
    from assess_qwen38_later_family_live import assess
    from replay_qwen38_pos15_packet import verify_committed_packet

    cells = grade(packet_root, reference, capture_manifest, start)["cells"]
    assess(joint_root, "control", joint=True)
    templates = [load(joint_root, "control", 5, rank)[0] for rank in (0, 1)]
    result = []
    for cell in cells:
        packet = load_graded(packet_root, cell, start)
        rank, layer, accepted = (packet[k] for k in ("rank", "layer", "accepted"))
        v = packet["values"]
        dense, pool = verify_committed_packet(dict(packet, gated=False), rank, accepted, packet["post"])
        history = torch.cat((v["history"], v["mixed"].T), dim=1)
        for offset, position in enumerate(packet["packet"]):
            entry = {
                key: v[key]
                for key in ("weight", "storage_shape", "storage_strides", "mixed_strides")
            }
            entry.update(
                current=v["mixed"][offset],
                history=history[:, offset:offset + 3].contiguous(),
                bias=None,
                accepted=accepted,
                verifier_offset=offset,
            )
            parts = [v[key][offset].reshape(-1) for key in ("q", "k", "v")]
            expected = torch.cat(parts)
            serial = dict(
                templates[rank],
                **{key: entry[key] for key in ("current", "history", "weight", "bias")},
            )
            verifier = replay(entry, parts, "mtp")
            stock, stock_state = replay(serial, parts, "control", capture_state=True)
            compact, compact_state = replay(
                serial, parts, "control", single_row_r4d=True, capture_state=True
            )
            next_window = history[:, offset + 1:offset + 4]
            if any(
                digest(a) != digest(b)
                for a, b in (
                    (verifier, expected),
                    (compact, expected),
                    (stock_state, next_window),
                    (compact_state, next_window),
                )
            ):
                raise ValueError(f"committed convolution replay differs at {(rank, layer, position)}")
            native_entry = v["packet_entry"] if offset == 0 else pool[offset]
            result.append(
                dict(
                    rank=rank,
                    layer=layer,
                    position=position,
                    accepted=accepted,
                    stock_differing_words=int(
                        (stock.view(torch.int16) != expected.view(torch.int16)).sum()
                    ),
                    current=digest(entry["current"]),
                    history=digest(entry["history"]),
                    weight=digest(entry["weight"]),
                    stock_output=digest(stock),
                    verifier_output=digest(verifier),
                    compact_output=digest(compact),
                    serial_next=digest(next_window),
                    recurrence_entry=digest(native_entry),
                    recurrence_next=packet["post"][offset],
                    recurrence_output=digest(dense[offset]),
                )
            )
    return result
