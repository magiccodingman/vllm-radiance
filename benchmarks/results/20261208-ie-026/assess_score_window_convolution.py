"""Authenticate first-wave GDN convolution packets and compare their CPU references."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_qwen38_conv_arithmetic import arithmetic, digest, round_finite_bf16
from screen_gdn30_convolution import convolution_weight
from replay_qkvz_family import checkpoint_weight
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection


def read(path):
    return json.loads(private_bytes(path, 128 * 1024))


def mismatch(left, right):
    return int((left.view(torch.int16) != right.view(torch.int16)).sum())


def capture(root, layer, rank, arm, weight, *, with_frame=False, position=49):
    prefix, rows = ("solo-", 4) if arm == "solo" else ("", 8)
    name = f"{prefix}first-decode-panel-gdn-conv-operands-layer-{layer}-position-{position}-rank-{rank}.pt"
    frame = torch.load(BytesIO(private_bytes(root / name, 512 * 1024)), weights_only=True)
    if ((frame["position"], frame["rank"], frame["layer"], frame["focal_slot"], frame["activation"])
            != (position, rank, layer, 0, "silu")
            or frame["starts"] != list(range(0, rows + 1, 4))
            or len(frame["accepted"]) != rows // 4 or any(not 1 <= n <= 4 for n in frame["accepted"])
            or frame["input"].shape != (rows, 4096) or frame["output"].shape != (rows, 4096)
            or frame["state"].shape != (rows // 4, 4096, 6)
            or frame["written_state"].shape != frame["state"].shape
            or any(frame[key].dtype != torch.bfloat16 for key in ("input", "output", "state", "written_state"))
            or digest(frame["weight"]) != digest(weight)):
        raise ValueError(f"Invalid private first-wave packet for layer {layer} {arm} rank {rank}")
    positions = range(position, position + 4)
    site = "gdn" if layer == 2 else f"gdn{layer}"
    for slot, pos in enumerate(positions):
        row = read(root / f"{prefix}first-decode-panel-decoder-position-{pos}-rank-{rank}.json")
        if ((row["position"], row["rank"], row["index"], row["native_rows"]) != (pos, rank, slot, rows)
                or any(digest(frame[key][slot]) != row["boundaries"][f"{site}.{tap}"]["sha256"]
                       for key, tap in (("input", "qkv"), ("output", "conv")))):
            raise ValueError(f"QKV or convolution capture lost position {pos} on rank {rank}")
    state_file = "gdn-state" if layer == 2 else f"gdn{layer}-state"
    receipt = read(root / f"{prefix}first-decode-panel-{state_file}-position-{position}-rank-{rank}.json")
    state = receipt["layers"]["2"] if layer == 2 else receipt["state"]
    first, stop = state["history_window"]
    history = frame["state"][0, :, first:stop]
    if (stop - first != 3 or first != frame["accepted"][0] - 1
            or state["conv_slot"] != frame["physical_slots"][0]
            or digest(history) != state["convolution"]["sha256"]):
        raise ValueError("Convolution capture does not match the sealed native history read")
    packets = [torch.cat((history.T, frame["input"][:4]))]
    if rows == 8:
        offset = frame["accepted"][1] - 1
        packets.append(torch.cat((frame["state"][1, :, offset:offset + 3].T, frame["input"][4:])))
    expected = torch.stack([packet[-6:].T for packet in packets])
    if with_frame:
        return frame
    return packets[0], frame["output"][:4], mismatch(expected, frame["written_state"])


def certify(run, trace, checkpoint, *, layers=(2, 14)):
    if (trace["run"] != run.name or not trace["restored_stream"]["done"]
            or trace["peer_full_logit_rows_exact"] != 16 or not trace["stock_bracket_exact"]
            or (14 in layers and not trace["gdn14_entry_state"])):
        raise ValueError("Convolution operands require the graded frozen state panel")
    root = run / "observer/forced-mode"
    results = []
    for layer in layers:
        for rank in (0, 1):
            weight = convolution_weight(checkpoint, rank, layer)
            a, b = [capture(root, layer, rank, arm, weight) for arm in ("solo", "grouped")]
            solo, solo_out, solo_state_delta = a
            grouped, grouped_out, grouped_state_delta = b
            entry_history_words = mismatch(solo[:3], grouped[:3])
            if entry_history_words and layer != 10:
                raise ValueError("First-wave control does not have matching entry history")

            def model(window):
                values, weights = window.double().numpy(), weight.double().numpy()
                result = arithmetic(values, weights, np.zeros(values.shape[0]))
                preactivation = round_finite_bf16((values * weights).sum(axis=1)).float().numpy()
                result["bf16_preactivation_fp32_silu"] = round_finite_bf16(
                    preactivation / (np.float32(1) + np.exp(-preactivation))
                )
                return result

            rows = []
            for row in range(4):
                left, right = solo[row:row + 4].T, grouped[row:row + 4].T
                left_ref, right_ref = model(left), model(right)
                history_only = model(torch.cat((right[:, :-1], left[:, -1:]), dim=1))
                current_only = model(torch.cat((left[:, :-1], right[:, -1:]), dim=1))
                exact_key = "fp64_division"
                rows.append(dict(
                    position=49 + row,
                    different_current_words=mismatch(left[:, -1], right[:, -1]),
                    different_history_words=mismatch(left[:, :-1], right[:, :-1]),
                    stock_output_words=mismatch(solo_out[row], grouped_out[row]),
                    cpu_output_words=mismatch(left_ref[exact_key], right_ref[exact_key]),
                    history_only_output_words=mismatch(left_ref[exact_key], history_only[exact_key]),
                    current_only_output_words=mismatch(left_ref[exact_key], current_only[exact_key]),
                    stock_vs_cpu={
                        "solo": {name: mismatch(solo_out[row], out) for name, out in left_ref.items()},
                        "grouped": {name: mismatch(grouped_out[row], out) for name, out in right_ref.items()},
                    },
                ))
            result = dict(layer=layer, rank=rank, weight_sha256=digest(weight), rows=rows,
                          written_state_mismatch_words=dict(solo=solo_state_delta, grouped=grouped_state_delta))
            if layer == 10:
                result["entry_history_words"] = entry_history_words
            results.append(result)
    return dict(run=run.name, reference="Bounded CPU arithmetic models", results=results)


def certify_packed(run, trace, checkpoint, *, payload_dir=None, layers=(2, 14)):
    """Bind packed QKVZ to the live convolution and independently round both arms."""
    if (trace["run"] != run.name or not trace["restored_stream"]["done"]
            or not trace["stock_bracket_exact"] or trace["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Packed projection requires the graded first-wave packet")
    root = run / "observer/forced-mode"
    results = []
    for layer in layers:
        for rank in (0, 1):
            weight = checkpoint_weight(checkpoint, rank, layer)
            expected_weight = digest(weight)
            convolution = convolution_weight(checkpoint, rank, layer)
            operands, references = {}, {}
            for arm, prefix, width in (("solo", "solo-", 4), ("grouped", "", 8)):
                path = root / f"{prefix}first-decode-panel-gdn-packed-operands-layer-{layer}-position-49-rank-{rank}.pt"
                frame = torch.load(BytesIO(private_bytes(path, 128 * 1024)), weights_only=True)
                conv = capture(root, layer, rank, arm, convolution, with_frame=True)
                if ((frame["layer"], frame["rank"], frame["position"], frame["rows"]) != (layer, rank, 49, width)
                        or frame["input"].shape != (4, 2048) or frame["output"].shape != (4, 6144)
                        or any(frame[name].dtype != torch.bfloat16 for name in ("input", "output"))
                        or frame["weight_sha256"] != expected_weight
                        or mismatch(frame["output"][:, :4096], conv["input"][:4])):
                    raise ValueError("Packed projection is not the observed checkpoint convolution producer")
                for pos, value in enumerate(frame["input"], 49):
                    receipt = read(root / f"{prefix}first-decode-panel-decoder-position-{pos}-rank-{rank}.json")
                    if digest(value) != receipt["boundaries"][f"layer{layer}.attention_input"]["sha256"]:
                        raise ValueError("Packed projection input changed its observed attention row")
                reference, proof = certify_tiled_fp64_bf16_projection(frame["input"], weight)
                words = sum(tile["fp64_interval_certified"] + tile["exact_rational_checks"] for tile in proof)
                if words != reference.numel():
                    raise ValueError("Packed checkpoint certificate does not cover every output word")
                operands[arm], references[arm] = frame, reference
            rows = []
            for row in range(4):
                a, b = (operands[arm]["output"][row] for arm in ("solo", "grouped"))
                rows.append(dict(
                    position=49 + row,
                    matched_input=not mismatch(operands["solo"]["input"][row], operands["grouped"]["input"][row]),
                    stock_qkv_words=mismatch(a[:4096], b[:4096]),
                    stock_z_words=mismatch(a[4096:], b[4096:]),
                    reference_qkv_words=mismatch(references["solo"][row, :4096], references["grouped"][row, :4096]),
                    stock_vs_exact={
                        arm: {section: mismatch(operands[arm]["output"][row, span], references[arm][row, span])
                              for section, span in (("qkv", slice(4096)), ("z", slice(4096, None)))}
                        for arm in operands
                    },
                ))
            causal_rows = []
            if payload_dir is not None:
                for row, report in enumerate(rows):
                    if not report["matched_input"] or not any(x["qkv"] for x in report["stock_vs_exact"].values()):
                        continue
                    exact = references["solo"][row, :4096].contiguous()
                    if mismatch(exact, references["grouped"][row, :4096]):
                        raise ValueError("Matched packed inputs produced different independent references")
                    name = f"gdn-qkv-layer-{layer}-position-{49 + row}-rank-{rank}.bf16"
                    path = payload_dir / name
                    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(exact.view(torch.uint8).numpy().tobytes())
                    causal_rows.append(dict(
                        position=49 + row, payload=name, reference_sha256=digest(exact),
                        input_sha256=digest(operands["solo"]["input"][row]),
                        arms={
                            arm: dict(
                                packed_sha256=digest(frame["output"][row]),
                                coordinates=(frame["output"][row, :4096].view(torch.int16)
                                             != exact.view(torch.int16)).nonzero().flatten().tolist(),
                            )
                            for arm, frame in operands.items()
                        },
                    ))
            results.append(dict(layer=layer, rank=rank, weight_sha256=expected_weight,
                                certified_words_per_arm=4 * 6144, rows=rows, causal_rows=causal_rows))
    return dict(run=run.name, results=results)





def certify_later_gdn_convolution(run, trace, checkpoint, *, layer=1, positions=(53, 57)):
    """Factor the observed GDN output differences into entry history and current input."""
    if trace["run"] != run.name or not trace["stock_bracket_exact"] or not trace["restored_stream"]["done"]:
        raise ValueError(f"Block {layer} convolution requires the graded frozen score window")
    root = run / "observer/forced-mode"
    result = {}
    for rank in (0, 1):
        weight = convolution_weight(checkpoint, rank, layer)
        weights = weight.double().numpy()

        def reference(window):
            values = window.T.double().numpy()
            return arithmetic(values, weights, np.zeros(values.shape[0]))["fp64_division"]

        result[rank] = {}
        for position in positions:
            solo, solo_out, solo_state = capture(root, layer, rank, "solo", weight, position=position)
            grouped, grouped_out, grouped_state = capture(root, layer, rank, "grouped", weight, position=position)
            rows = {}
            for i in range(4):
                left, right = solo[i:i + 4], grouped[i:i + 4]
                ref_left, ref_right = reference(left), reference(right)
                history_only = reference(torch.cat((right[:-1], left[-1:])))
                current_only = reference(torch.cat((left[:-1], right[-1:])))
                rows[position + i] = dict(
                    input_words=mismatch(left[-1], right[-1]), history_words=mismatch(left[:-1], right[:-1]),
                    stock_output_words=mismatch(solo_out[i], grouped_out[i]),
                    reference_output_words=mismatch(ref_left, ref_right),
                    history_only_words=mismatch(ref_left, history_only),
                    current_only_words=mismatch(ref_left, current_only),
                    stock_vs_reference={"solo": mismatch(solo_out[i], ref_left),
                                        "grouped": mismatch(grouped_out[i], ref_right)},
                )
            result[rank][position] = dict(
                weight_sha256=digest(weight), state_write_mismatches={"solo": solo_state, "grouped": grouped_state},
                rows=rows,
            )
    return result


def certify_later_gdn1_convolution(run, trace, checkpoint):
    return certify_later_gdn_convolution(run, trace, checkpoint)


def compare_later_gdn1_waves(run, trace, *, include_tail=False):
    positions = (53, 57, 61) if include_tail else (53, 57)
    return compare_gdn_waves(run, trace, layer=1, positions=positions)


def compare_gdn_waves(run, trace, *, layer, positions):
    """Bind native GDN entry and output packets before comparing focal state and operands."""
    root = run / "observer/forced-mode"
    if (trace["run"] != run.name or not trace["stock_bracket_exact"]
            or trace["peer_full_logit_rows_exact"] != 16 or not trace["restored_stream"]["done"]
            or len(trace["combined_projection_receipts"]) != 2):
        raise ValueError("Later GDN waves require the graded combined replay")
    result = {}
    for position in positions:
        scored = 3 if (layer, position) == (1, 61) else 4
        result[position] = {}
        for rank in (0, 1):
            arms, entries = {}, {}
            for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
                capture = root / f"{prefix}first-decode-panel-gdn{layer}-recurrence-position-{position}-rank-{rank}.pt"
                packet = torch.load(BytesIO(private_bytes(capture, 18 * 1024**2)), weights_only=True)
                state_path = root / f"{prefix}first-decode-panel-gdn{layer}-state-position-{position}-rank-{rank}.json"
                state = read(state_path)
                entry = state["state"]
                slots, index_rows, counts = (packet[key] for key in ("slots", "indices", "counts"))
                operands = packet["operands"]
                if ((packet["position"], packet["rank"], packet["rows"], state["position"], state["rank"])
                        != (position, rank, rows, position, rank)
                        or len(slots) != rows or sorted({slot for row in index_rows for slot in row}) != slots
                        or len(index_rows) != rows // 4 or any(len(row) != 4 for row in index_rows)
                        or len(counts) != rows // 4 or any(not 1 <= count <= 4 for count in counts)
                        or packet["initial"].shape != packet["written"].shape or packet["initial"].shape[0] != rows
                        or any(packet[key].dtype != torch.float32 for key in ("initial", "written"))
                        or packet["output"].shape[:2] != (1, rows)
                        or set(operands) != {"q", "k", "v", "a", "b", "A_log", "dt_bias"}
                        or any(operands[key].shape[:2] != (1, rows) for key in ("q", "k", "v"))):
                    raise ValueError(f"Block {layer} native recurrence descriptor changed")
                selected = [slots.index(slot) for slot in index_rows[0]]
                before = packet["initial"][selected[counts[0] - 1]]
                if (index_rows[0][counts[0] - 1] != entry["recurrent_slot"] or counts[0] != entry["accepted"]
                        or digest(before) != entry["recurrent"]["sha256"]):
                    raise ValueError(f"Block {layer} recurrence packet does not bind to the focal entry read")
                out = packet["output"][0, :4]
                for offset in range(scored):
                    row = read(root / f"{prefix}first-decode-panel-decoder-position-{position+offset}-rank-{rank}.json")
                    if (row["history_sha256"] != state["history_sha256"]
                            or digest(out[offset]) != row["boundaries"][f"gdn{layer}.recurrent"]["sha256"]):
                        raise ValueError(f"Block {layer} recurrence packet does not bind to the focal output")
                written = packet["written"][selected]
                arms[arm] = dict(initial=digest(before), written=[digest(t) for t in written[:scored]],
                                 output=[digest(t) for t in out[:scored]],
                                 qkvab={key: [digest(t) for t in operands[key].reshape(rows, -1)[:scored]]
                                        for key in ("q", "k", "v", "a", "b")},
                                 constants={key: digest(operands[key]) for key in ("A_log", "dt_bias")})
                entries[arm] = {"accepted": counts[0], "convolution": entry["convolution"]["sha256"],
                                "recurrent": entry["recurrent"]["sha256"]}
            solo, grouped = arms["solo"], arms["grouped"]
            exact = {key: [x == y for x, y in zip(solo[key], grouped[key], strict=True)]
                     for key in ("written", "output")}
            exact["operands"] = {key: [x == y for x, y in zip(solo["qkvab"][key], grouped["qkvab"][key], strict=True)]
                                 for key in solo["qkvab"]}
            exact.update(entry_recurrent=solo["initial"] == grouped["initial"],
                         entry_convolution=entries["solo"]["convolution"] == entries["grouped"]["convolution"],
                         constants=solo["constants"] == grouped["constants"])
            result[position][rank] = dict(entries=entries, exact=exact, focal_sha256=arms)
    return result


def replay_panel_recurrence(root, rank, frames, canonical_conv, *, layer=6, payload_dir=None,
                            slot_sensitivity=False, observed_slot7=None):
    """Reproduce the native recurrence before substituting the matched convolution wave."""
    from vllm.third_party.flash_linear_attention.ops import fused_sigmoid_gating_delta_rule_update

    def exact(left, right):
        return left.shape == right.shape and left.dtype == right.dtype and digest(left) == digest(right)

    captures = {}
    slot_checks = {}
    results = {}
    for arm, prefix in (("solo", "solo-"), ("grouped", "")):
        path = root / f"{prefix}first-decode-panel-gdn{layer}-recurrence-position-49-rank-{rank}.pt"
        packet = torch.load(BytesIO(private_bytes(path, 18 * 1024**2)), weights_only=True)
        frame = frames[arm]
        owners = len(frame["accepted"])
        rows = 4 * owners
        physical = packet["slots"]
        operands = packet["operands"]
        if ((packet["position"], packet["rank"], packet["rows"], packet["counts"])
                != (49, rank, rows, frame["accepted"]) or sorted({i for row in packet["indices"] for i in row}) != physical
                or len(physical) != rows or len(packet["indices"]) != owners
                or any(len(row) != 4 for row in packet["indices"])
                or set(operands) != {"q", "k", "v", "a", "b", "A_log", "dt_bias"}
                or packet["initial"].shape != packet["written"].shape or packet["initial"].shape[0] != rows
                or packet["initial"].dtype != torch.float32 or packet["written"].dtype != torch.float32
                or packet["output"].shape[:2] != (1, rows)
                or any(operands[name].shape[:2] != (1, rows) for name in ("q", "k", "v"))):
            raise ValueError(f"Block {layer} recurrence packet changed the native descriptor")
        entry = read(root / f"{prefix}first-decode-panel-gdn{layer}-state-position-49-rank-{rank}.json")["state"]
        read_slot = packet["indices"][0][packet["counts"][0] - 1]
        if read_slot != entry["recurrent_slot"] or digest(packet["initial"][physical.index(read_slot)]) != entry["recurrent"]["sha256"]:
            raise ValueError(f"Block {layer} recurrence packet lost the authenticated initial state")
        for offset in range(4):
            receipt = read(root / f"{prefix}first-decode-panel-decoder-position-{49+offset}-rank-{rank}.json")
            captured_sha = digest(packet["output"][0, offset])
            observed_sha = receipt["boundaries"][f"gdn{layer}.recurrent"]["sha256"]
            if captured_sha != observed_sha:
                plan_file = root / "gdn21-successor-recurrent-causal.json"
                if (layer, rank, offset) != (21, 1, 2) or not plan_file.is_file():
                    raise ValueError(f"Block {layer} recurrence output lost its focal row identity")
                plan = read(plan_file)
                replacement = read(root / f"gdn21-successor-recurrent-{arm}.json")
                ordered = [physical.index(i) for owner in packet["indices"] for i in owner]
                if (captured_sha != plan["stock_sha256"][arm] or observed_sha != plan["reference_sha256"]
                        or replacement != dict(position=51, rank=1, rows=rows, index=2,
                                               coordinates=[] if arm == "solo" else plan["coordinate"],
                                               output_sha256=observed_sha,
                                               state_writes_sha256=digest(packet["written"][ordered]))):
                    raise ValueError("Block 21 replay lost its stock or effective position 51 identity")
        widths = [operands[name][0, 0].numel() for name in ("q", "k", "v")]
        packed = torch.cat([operands[name].reshape(rows, width) for name, width in
                            zip(("q", "k", "v"), widths, strict=True)], dim=1)
        if mismatch(packed, frame["output"]):
            raise ValueError("Captured recurrence operands do not match the native convolution output")

        def copy_strided(value, strides, shape=None):
            shape = value.shape if shape is None else shape
            span = 1 + sum((length - 1) * step for length, step in zip(shape, strides, strict=True))
            if not 0 < span * value.element_size() <= 32 * 1024**2:
                raise ValueError(f"Block {layer} recurrent operand exceeds compact scratch allocation")
            out = torch.empty_strided(shape, strides, device="cuda", dtype=value.dtype)
            if shape == value.shape:
                out.copy_(value)
            return out

        def replay(overrides, zero_logical_slot=None):
            inner_shape, inner_strides = packet["initial"].shape[1:], packet["state_stride"][1:]
            slot_span = 1 + sum((length - 1) * step for length, step in zip(inner_shape, inner_strides, strict=True))
            if any(step <= 0 for step in inner_strides) or packet["state_stride"][0] < slot_span:
                raise ValueError(f"Block {layer} recurrent slots overlap or have invalid inner strides")
            # Compact only the outer slot stride. The native layout inside each slot is unchanged.
            state = copy_strided(packet["initial"], (slot_span, *inner_strides), (rows + 1, *inner_shape))
            state[0].zero_()
            state[1:].copy_(packet["initial"])
            compact = {slot: index + 1 for index, slot in enumerate(physical)}
            if zero_logical_slot is not None:
                owner, offset = divmod(zero_logical_slot, 4)
                physical_slot = packet["indices"][owner][offset]
                slot = state[compact[physical_slot]]
                if not torch.count_nonzero(slot):
                    raise ValueError(f"Block {layer} slot perturbation must change the operand")
                if zero_logical_slot == 7 and observed_slot7 is not None:
                    if (observed_slot7.dtype != slot.dtype or observed_slot7.shape != slot.shape
                            or digest(observed_slot7) == digest(slot.cpu())):
                        raise ValueError("Observed alternate slot must differ and match the native shape and dtype")
                    slot.copy_(observed_slot7)
                else:
                    slot.zero_()
            idx = torch.tensor([[compact[slot] for slot in row] for row in packet["indices"]],
                               dtype=torch.int32, device="cuda")
            args = {name: copy_strided(overrides.get(name, value), packet["strides"][name])
                    for name, value in operands.items()}
            out, _ = fused_sigmoid_gating_delta_rule_update(
                **args, initial_state=state, inplace_final_state=True,
                cu_seqlens=torch.tensor(frame["starts"], dtype=torch.int32, device="cuda"),
                ssm_state_indices=idx, num_accepted_tokens=torch.tensor(packet["counts"], dtype=torch.int32, device="cuda"),
                use_qk_l2norm_in_kernel=True, beta_scale=packet["beta_scale"],
            )
            if torch.count_nonzero(state[0]):
                raise ValueError(f"Block {layer} recurrence changed the unused compact state slot")
            return out.cpu().contiguous(), state[1:].cpu().contiguous()

        output, written = replay({})
        if not exact(output, packet["output"]) or not exact(written, packet["written"]):
            raise ValueError(f"Block {layer} uninjected native recurrence did not reproduce the capture")
        matched = packed.clone()
        matched[:4].copy_(canonical_conv[arm])
        replacement = {name: section.reshape(operands[name].shape).contiguous()
                       for name, section in zip(("q", "k", "v"), matched.split(widths, dim=1), strict=True)}
        corrected, state = replay(replacement)
        peer_slots = [physical.index(slot) for row in packet["indices"][1:] for slot in row]
        if peer_slots and (not exact(corrected[:, 4:], output[:, 4:])
                           or not exact(state[peer_slots], written[peer_slots])):
            raise ValueError(f"Block {layer} recurrence replay changed unrelated peer outputs or state")
        if slot_sensitivity and arm == "grouped":
            if packet["counts"] != [1, 1]:
                raise ValueError(f"Block {layer} slot comparison requires the exact one-accepted-token schedule")
            for name, changes, control_out, control_writes in (
                    ("stock", {}, output, written), ("corrected_k" if layer == 32 else "corrected_q", replacement, corrected, state)):
                dirty_out, dirty_writes = replay(changes, zero_logical_slot=7)
                read_out, read_writes = replay(changes, zero_logical_slot=4)
                observation = {
                    "unread_slot": 7, "native_read_slot_positive_control": 4,
                    "unread_slot_input": "observed" if observed_slot7 is not None else "zero",
                    "unread_all_output_exact": exact(dirty_out, control_out),
                    "unread_all_written_slots_exact": exact(dirty_writes, control_writes),
                    "positive_peer_output_changes": mismatch(read_out[:, 4:], control_out[:, 4:]),
                    "positive_focal_output_exact": exact(read_out[:, :4], control_out[:, :4]),
                    "positive_state_write_changed": not exact(read_writes, control_writes),
                }
                if not (observation["unread_all_output_exact"] and observation["unread_all_written_slots_exact"]
                        and observation["positive_peer_output_changes"]
                        and observation["positive_focal_output_exact"] and observation["positive_state_write_changed"]):
                    raise ValueError(f"Block {layer} slot sensitivity contradicted the hypothesis: {observation}")
                slot_checks[name] = observation
        captures[arm] = output[0, :4]
        results[arm] = (corrected[0, :4], state[[physical.index(slot) for slot in packet["indices"][0]]])
    receipt = dict(
        stock_reproduced=True, peers_exact=True,
        stock_different_words=[mismatch(a, b) for a, b in zip(captures["solo"], captures["grouped"], strict=True)],
        corrected_different_words=[mismatch(a, b) for a, b in zip(results["solo"][0], results["grouped"][0], strict=True)],
        corrected_state_different_words=int((results["solo"][1].view(torch.int32)
                                             != results["grouped"][1].view(torch.int32)).sum()),
    )
    if slot_checks:
        receipt["slot_sensitivity"] = slot_checks
    if layer == 10:
        receipt["position52_different_stock_words"] = {
            arm: mismatch(captures[arm][3], results[arm][0][3]) for arm in captures
        }
        receipt["position52_canonical_sha256"] = {
            arm: digest(results[arm][0][3]) for arm in results
        }
    if payload_dir is not None:
        if (layer not in (6, 10) or any(receipt["corrected_different_words"])
                or receipt["corrected_state_different_words"]):
            raise ValueError("Block 6 export requires exact recurrence outputs and written state")
        focal = results["solo"][0][3].contiguous()
        if focal.dtype != torch.bfloat16 or focal.numel() != 2048:
            raise ValueError("Unexpected Block 6 position 52 descriptor")
        name = f"gdn{layer}-recurrent-position-52-rank-{rank}.bf16"
        fd = os.open(payload_dir / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(focal.view(torch.uint8).numpy().tobytes())
        receipt["position52"] = dict(
            payload=name,
            reference_sha256=digest(focal),
            stock_sha256={arm: digest(rows[3]) for arm, rows in captures.items()},
            different_stock_words={arm: mismatch(rows[3], focal) for arm, rows in captures.items()},
        )
    return receipt


def native_factorial(run, trace, checkpoint, rank, *, block6_reference=None, block10_reference=None, block21_reference=None, payload_dir=None):
    """Reproduce both native arms, then change one focal operand factor at a time."""
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update

    if (trace["run"] != run.name or not trace["restored_stream"]["done"]
            or not trace["stock_bracket_exact"] or trace["peer_full_logit_rows_exact"] != 16):
        raise ValueError("Native replay requires the graded first-wave packet")
    if payload_dir is not None and not (
            (block6_reference is not None and trace.get("gdn6_recurrence_frozen"))
            or (block10_reference is not None and trace.get("block10_native_packet_frozen"))):
        raise ValueError("Export requires certified projection operands and a frozen native packet")
    if torch.cuda.device_count() != 1:
        raise ValueError("Native replay requires one explicitly pinned physical device")

    def empty(shape, stride):
        span = 1 + sum((length - 1) * step for length, step in zip(shape, stride, strict=True))
        if not 0 < span * 2 <= 32 * 1024**2:
            raise ValueError("Native convolution replay exceeded its allocation envelope")
        return torch.empty_strided(shape, stride, device="cuda", dtype=torch.bfloat16)

    def replay(frame, tokens, focal_state):
        owners = len(frame["accepted"])
        qkv = empty(frame["input"].shape, frame["input_stride"])
        qkv.copy_(frame["input"])
        qkv[:4].copy_(tokens)
        state = empty((owners + 1, 4096, 6), frame["state_stride"])
        state[0].zero_()
        state[1:owners + 1].copy_(frame["state"])
        state[1].copy_(focal_state)
        weight = empty(frame["weight"].shape, frame["weight_stride"])
        weight.copy_(frame["weight"])
        result = causal_conv1d_update(
            qkv, state, weight, None, "silu",
            conv_state_indices=torch.arange(1, owners + 1, device="cuda", dtype=torch.int32),
            num_accepted_tokens=torch.tensor(frame["accepted"], device="cuda", dtype=torch.int32),
            query_start_loc=torch.tensor(frame["starts"], device="cuda", dtype=torch.int32),
            max_query_len=4, validate_data=False,
        )
        if torch.count_nonzero(state[0]):
            raise ValueError("Native convolution modified the unused state slot")
        return result.cpu(), state[1:owners + 1].cpu().contiguous()

    root = run / "observer/forced-mode"
    if block21_reference is not None:
        if rank != 1 or len(trace["gdn21_entry_state"]) != 2 or len(trace["later_projection_receipts"]) != 6:
            raise ValueError("Block 21 replay requires the graded native state capture and rank 1")
        certificate = json.loads((block21_reference / "certificate.json").read_text())
        row, = certificate["ranks"]["1"]["causal_rows"]
        if (row["position"] != 50 or row["arms"]["solo"]["coordinates"]
                or row["arms"]["grouped"]["coordinates"] != [1910]):
            raise ValueError("Block 21 reference changed the observed predecessor word")
        raw = private_bytes(block21_reference / row["payload"], 8192)
        reference = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
        if reference.shape != (4096,) or digest(reference) != row["reference_sha256"]:
            raise ValueError("Block 21 predecessor payload changed")
        weight = convolution_weight(checkpoint, rank, 21)
        frames = {arm: capture(root, 21, rank, arm, weight, with_frame=True) for arm in ("solo", "grouped")}
        solo, grouped = frames.values()
        for frame in frames.values():
            stock, written = replay(frame, frame["input"][:4], frame["state"][0])
            if mismatch(stock, frame["output"]) or mismatch(written, frame["written_state"]):
                raise ValueError("Uninjected Block 21 replay differs from live output or writes")
        if mismatch(reference, solo["input"][1]):
            raise ValueError("The Block 21 solo convolution operand no longer matches its certificate")
        grouped_tokens = grouped["input"][:4].clone()
        changed = (grouped_tokens[1].view(torch.int16) != reference.view(torch.int16)).nonzero().flatten().tolist()
        if changed != [1910]:
            raise ValueError("Block 21 grouped convolution operand escaped the certified coordinate")
        grouped_tokens[1].copy_(reference)
        output, written = replay(grouped, grouped_tokens, grouped["state"][0])
        if mismatch(output[4:], grouped["output"][4:]) or mismatch(written[1:], grouped["written_state"][1:]):
            raise ValueError("Block 21 predecessor replay changed a peer output or state")
        recurrence = replay_panel_recurrence(
            root, rank, frames, {"solo": solo["output"][:4], "grouped": output[:4]}, layer=21,
        ) if trace.get("gdn21_recurrence_frozen") else None
        return dict(
            run=run.name, layer=21, rank=rank, changed_position=50, coordinates=changed, recurrence=recurrence,
            native_stock_reproduced=True, peers_exact=True,
            entry_state=trace["gdn21_entry_state"]["1"]["comparisons"],
            stock_cross_arm_output_differences={49+i: mismatch(solo["output"][i], grouped["output"][i])
                                                for i in range(4)},
            corrected_cross_arm_output_differences={49+i: mismatch(solo["output"][i], output[i])
                                                    for i in range(4)},
        )

    if block6_reference is not None or block10_reference is not None:
        block = 6 if block10_reference is None else 10
        reference_dir = block6_reference if block == 6 else block10_reference
        if block == 6 and (not (trace["successor_operands_frozen"] or trace.get("gdn6_recurrence_frozen"))
                or len(trace["gdn6_entry_state"]) != 2
                or not all(trace["gdn6_entry_state"][str(rank)]["comparisons"].values())):
            raise ValueError("Block 6 requires the graded capture and equivalent entry state")
        certificate = json.loads((reference_dir / "certificate.json").read_text())
        if block == 10:
            if not trace.get("block10_native_packet_frozen") or certificate["run"] != run.name:
                raise ValueError("Block 10 replay requires a certified and graded observation")
            cell = next(result for result in certificate["results"]
                        if (result["layer"], result["rank"]) == (block, rank))
        else:
            cell = certificate["ranks"][str(rank)]
        weight = convolution_weight(checkpoint, rank, block)
        frames = {arm: capture(root, block, rank, arm, weight, with_frame=True) for arm in ("solo", "grouped")}
        if block == 10:
            histories = [frame["state"][0, :, frame["accepted"][0] - 1:frame["accepted"][0] + 2]
                         for frame in frames.values()]
            if mismatch(*histories):
                raise ValueError("Block 10 replay requires equivalent first-wave convolution history")
        results = {}
        stock = {}
        corrected_inputs = {}
        for arm, frame in frames.items():
            tokens = frame["input"][:4].clone()
            output, written = replay(frame, tokens, frame["state"][0])
            if mismatch(output, frame["output"]) or mismatch(written, frame["written_state"]):
                raise ValueError(f"Block {block} uninjected native replay differs from capture")
            stock[arm] = output[:4]
            for row in cell["causal_rows"]:
                index = row["position"] - 49
                if not 0 <= index < 4:
                    raise ValueError(f"Certified Block {block} row falls outside the authenticated wave")
                raw = private_bytes(reference_dir / row["payload"], 8192)
                target = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
                if target.shape != (4096,) or digest(target) != row["reference_sha256"]:
                    raise ValueError(f"Block {block} reference payload changed")
                changed = (tokens[index].view(torch.int16) != target.view(torch.int16)).nonzero().flatten().tolist()
                expected = [] if block == 6 and index == 3 else row["arms"][arm]["coordinates"]
                if changed != expected:
                    raise ValueError(f"Block {block} injection escaped its certified coordinates")
                tokens[index].copy_(target)
            corrected_inputs[arm] = tokens
            output, written = replay(frame, tokens, frame["state"][0])
            if mismatch(output[4:], frame["output"][4:]) or mismatch(written[1:], frame["written_state"][1:]):
                raise ValueError(f"Block {block} replay modified peer outputs or state")
            results[arm] = (output[:4], written[0])
        if mismatch(corrected_inputs["solo"], corrected_inputs["grouped"]):
            raise ValueError(f"Exact Block {block} QKV references did not converge")
        recurrence = None
        if block == 10 or trace.get("gdn6_recurrence_frozen"):
            recurrence = replay_panel_recurrence(
                root, rank, frames, {arm: value[0] for arm, value in results.items()}, layer=block, payload_dir=payload_dir,
            )
        return dict(run=run.name, layer=block, rank=rank, native_stock_reproduced=True, peers_exact=True,
                    recurrence=recurrence,
                    stock_output_differences_by_position={49+i: mismatch(a, b)
                        for i, (a, b) in enumerate(zip(stock["solo"], stock["grouped"], strict=True))},
                    canonical_output_differences_by_position={49+i: mismatch(a, b)
                        for i, (a, b) in enumerate(zip(results["solo"][0], results["grouped"][0], strict=True))},
                    canonical_written_state_differences=mismatch(results["solo"][1], results["grouped"][1]))

    results = []
    for layer, target_offset in ((2, 3), (14, 1)):
        weight = convolution_weight(checkpoint, rank, layer)
        frames = {arm: capture(root, layer, rank, arm, weight, with_frame=True) for arm in ("solo", "grouped")}
        solo, grouped = frames.values()
        a, b = solo["input"][:4], grouped["input"][:4]
        accepted = solo["accepted"][0]
        read_span = slice(accepted - 1, accepted + 2)
        if (accepted != grouped["accepted"][0]
                or mismatch(solo["state"][0, :, read_span], grouped["state"][0, :, read_span])):
            raise ValueError("Native factorial requires matched readable focal slot bytes and count")
        for frame in frames.values():
            value, state = replay(frame, frame["input"][:4], frame["state"][0])
            if mismatch(value, frame["output"]) or mismatch(state, frame["written_state"]):
                raise ValueError("Compact native replay failed to reproduce the original output or state")

        history_only = a.clone()
        history_only[:target_offset].copy_(b[:target_offset])
        current_only = a.clone()
        current_only[target_offset].copy_(b[target_offset])
        cases = dict(solo=a, grouped=b, history_only=history_only, current_only=current_only)
        outputs = {}
        for label, tokens in cases.items():
            outputs[label] = {}
            for arm, frame in frames.items():
                value, state = replay(frame, tokens, frame["state"][0])
                if mismatch(value[4:], frame["output"][4:]) or mismatch(state[1:], frame["written_state"][1:]):
                    raise ValueError("Matched native replay changed a peer output or state")
                outputs[label][arm] = value[:4]
        results.append(dict(
            layer=layer, rank=rank, position=49 + target_offset,
            geometry_output_words={label: mismatch(value["solo"], value["grouped"])
                                   for label, value in outputs.items()},
            focal_output_words_against_solo={
                label: mismatch(outputs["solo"]["solo"][target_offset], value["solo"][target_offset])
                for label, value in outputs.items()
            },
        ))
    return dict(run=run.name, rank=rank, results=results)


def bind_block21_successor(run, trace, native_run, native_proof, payload_dir):
    """Transfer the already reproduced native recurrence witness to the live checkpoint."""
    proof = native_proof["rank1"]
    if (trace["run"] != run.name or proof["run"] != native_run.name or proof["layer"] != 21
            or proof["rank"] != 1 or proof["changed_position"] != 50 or proof["coordinates"] != [1910]
            or not proof["recurrence"]["stock_reproduced"] or not proof["recurrence"]["peers_exact"]
            or proof["recurrence"]["corrected_different_words"][:3] != [0, 0, 0]
            or not trace["stock_bracket_exact"] or trace["peer_full_logit_rows_exact"] != 16
            or not trace["restored_stream"]["done"] or len(trace["head50_receipts"]) != 4):
        raise ValueError("Block 21 successor bind requires the graded native and current checkpoints")
    roots = [source / "observer/forced-mode" for source in (native_run, run)]
    stock = {}
    packet_hashes = {}
    for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
        name = f"{prefix}first-decode-panel-gdn21-recurrence-position-49-rank-1.pt"
        native, current = [torch.load(BytesIO(private_bytes(root / name, 18 * 1024**2)), weights_only=True)
                           for root in roots]

        def ordered_slots(packet):
            return [packet["slots"].index(index) for owner in packet["indices"] for index in owner]

        if any(current[key] != native[key] for key in
               ("position", "rank", "rows", "counts", "strides", "beta_scale")):
            raise ValueError(f"Block 21 {arm} native scheduling descriptor changed")
        if ((current["position"], current["rank"], current["rows"]) != (49, 1, rows)
                or current["state_stride"][1:] != native["state_stride"][1:]
                or current["operands"].keys() != native["operands"].keys()
                or any(digest(value) != digest(native["operands"][name])
                       for name, value in current["operands"].items())
                or any(digest(current[key][ordered_slots(current)]) != digest(native[key][ordered_slots(native)])
                       for key in ("initial", "written"))
                or digest(current["output"]) != digest(native["output"])):
            raise ValueError(f"Block 21 {arm} native operands, logical state slots or outputs changed")
        receipt = read(roots[1] / f"{prefix}first-decode-panel-decoder-position-51-rank-1.json")
        stock[arm] = current["output"][0, 2].contiguous()
        if (receipt["position"], receipt["index"], receipt["native_rows"], receipt["rank"]) != (51, 2, rows, 1):
            raise ValueError("Block 21 successor receipt lost the authenticated physical row")
        if digest(stock[arm]) != receipt["boundaries"]["gdn21.recurrent"]["sha256"]:
            raise ValueError("Block 21 successor row differs from the native output receipt")
        packet_hashes[arm] = dict(
            operands={name: digest(value) for name, value in current["operands"].items()},
            initial=digest(current["initial"][ordered_slots(current)]),
            written=digest(current["written"][ordered_slots(current)]),
            output=digest(current["output"]),
        )
    indices = (stock["solo"].view(torch.int16).flatten() != stock["grouped"].view(torch.int16).flatten()).nonzero().flatten().tolist()
    if len(indices) != proof["recurrence"]["stock_different_words"][2]:
        raise ValueError("Block 21 successor no longer has the independently reproduced discrepancy")
    name = "gdn21-recurrent-position-51-rank-1.bf16"
    if stock["solo"].dtype != torch.bfloat16 or stock["solo"].numel() != 2048:
        raise ValueError("Block 21 successor payload changed descriptor")
    fd = os.open(payload_dir / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(stock["solo"].view(torch.uint8).numpy().tobytes())
    return dict(run=run.name, native_run=native_run.name, position=51, layer=21, rank=1,
                coordinate=indices, packet_sha256=packet_hashes,
                stock_sha256={arm: digest(value) for arm, value in stock.items()},
                payload=name, reference_sha256=digest(stock["solo"]))


def bind_block6_position52(run, trace, native_run, proof, payload_dir):
    """Authenticate a rank-local output substitution against the latest score window."""
    receipt = next(cell for cell in proof["ranks"] if cell["rank"] == 0)
    recurrence = receipt["recurrence"]
    export = recurrence["position52"]
    if (trace["run"] != run.name or receipt["run"] != native_run.name or receipt["layer"] != 6
            or not proof["restored_stream"]["done"] or not recurrence["stock_reproduced"]
            or not recurrence["peers_exact"] or any(recurrence["corrected_different_words"])
            or recurrence["corrected_state_different_words"]
            or export["different_stock_words"] != {"solo": 1, "grouped": 0}
            or not trace["stock_bracket_exact"] or trace["peer_full_logit_rows_exact"] != 16
            or not trace["restored_stream"]["done"] or len(trace["head51_receipts"]) != 4):
        raise ValueError("Block 6 successor bind requires passing native and score-window receipts")
    payload = "gdn6-recurrent-position-52-rank-0.bf16"
    raw = private_bytes(payload_dir / payload, 4096)
    reference = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
    if export["payload"] != payload or len(raw) != 4096 or digest(reference) != export["reference_sha256"]:
        raise ValueError("Position 52 recurrence payload changed")

    def fingerprint(packet):
        logical = [packet["slots"].index(index) for owner in packet["indices"] for index in owner]
        return dict(operands={name: digest(value) for name, value in packet["operands"].items()},
                    initial=digest(packet["initial"][logical]), written=digest(packet["written"][logical]),
                    output=digest(packet["output"]))

    packet_hashes = {}
    coordinate = None
    for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
        name = f"{prefix}first-decode-panel-gdn6-recurrence-position-49-rank-0.pt"
        old, current = [
            torch.load(BytesIO(private_bytes(path / "observer/forced-mode" / name, 18 * 1024**2)),
                       weights_only=True)
            for path in (native_run, run)
        ]
        checks = fingerprint(current)
        stock = current["output"][0, 3].flatten()
        if ((current["position"], current["rank"], current["rows"]) != (49, 0, rows)
                or any(old[key] != current[key] for key in ("position", "rank", "rows", "counts",
                                                            "strides", "beta_scale"))
                or old["state_stride"][1:] != current["state_stride"][1:]
                or checks != fingerprint(old)
                or digest(stock) != export["stock_sha256"][arm]):
            raise ValueError(f"Block 6 {arm} native packet changed")
        changed = (stock.view(torch.int16) != reference.view(torch.int16)).nonzero().flatten().tolist()
        if len(changed) != export["different_stock_words"][arm]:
            raise ValueError(f"Block 6 {arm} position 52 changed its certified discrepancy")
        if arm == "solo":
            coordinate = changed
        packet_hashes[arm] = checks

    return dict(run=run.name, native_run=native_run.name, position=52, layer=6, rank=0,
                coordinate=coordinate, packet_sha256=packet_hashes, payload=payload,
                stock_sha256=export["stock_sha256"], reference_sha256=export["reference_sha256"])


def seal_block21_after_block6(before, after, grouped_run=None):
    """Seal only a witnessed solo packet whose earlier recurrence rows remain exact."""
    prior, current = [run / "observer/forced-mode" for run in (before, after)]
    name = "first-decode-panel-gdn21-recurrence-position-49-rank-1.pt"
    stock, corrected = [
        torch.load(BytesIO(private_bytes(path, 18 * 1024**2)), weights_only=True)
        for path in (prior / f"solo-{name}", current / name)
    ]
    plan = read(current / "gdn6-successor-recurrent-causal.json")
    receipt = read(current / "gdn6-successor-recurrent-solo.json")
    if ((plan["run"], receipt["position"], receipt["rank"], receipt["coordinates"], receipt["output_sha256"])
            != (before.name, 52, 0, [813], plan["reference_sha256"])
            or any(stock[k] != corrected[k] for k in ("position", "rank", "rows", "counts", "strides", "beta_scale"))
            or (stock["position"], stock["rank"], stock["rows"], stock["counts"]) != (49, 1, 4, [1])):
        raise ValueError("Block 21 seal requires the witnessed position 52 intervention and original schedule")

    def state(packet, key):
        slots = [packet["slots"].index(index) for owner in packet["indices"] for index in owner]
        return packet[key][slots]

    if (digest(state(stock, "initial")) != digest(state(corrected, "initial"))
            or digest(state(stock, "written")[:3]) != digest(state(corrected, "written")[:3])
            or digest(stock["output"][0, :3]) != digest(corrected["output"][0, :3])
            or stock["operands"].keys() != corrected["operands"].keys()):
        raise ValueError("Block 21 corrected packet changed unchanged rows or entry state")
    for key, original in stock["operands"].items():
        observed = corrected["operands"][key]
        if key not in ("A_log", "dt_bias"):
            original, observed = original.reshape(4, -1)[:3], observed.reshape(4, -1)[:3]
        if digest(original) != digest(observed):
            raise ValueError(f"Block 21 corrected packet changed earlier {key} operands")
    seal = dict(position=52, rank=1, predecessor_reference_sha256=plan["reference_sha256"],
                packet_sha256=dict(operands={k: digest(v) for k, v in corrected["operands"].items()},
                                   initial=digest(state(corrected, "initial")),
                                   written=digest(state(corrected, "written")),
                                   output=digest(corrected["output"])))
    if grouped_run is not None:
        original, observed = [
            torch.load(BytesIO(private_bytes(root / name, 18 * 1024**2)), weights_only=True)
            for root in (prior, grouped_run / "observer/forced-mode")
        ]
        selected = [0, 1, 2, 3, 4, 7]
        initial = state(original, "initial")
        if ((original["rows"], original["counts"]) != (8, [1, 1])
                or any(original[k] != observed[k] for k in ("position", "rank", "rows", "counts", "strides", "beta_scale"))
                or original["operands"].keys() != observed["operands"].keys()
                or any(digest(value) != digest(observed["operands"][key])
                       for key, value in original["operands"].items())
                or digest(initial[selected]) != digest(state(observed, "initial")[selected])
                or digest(state(original, "written")) != digest(state(observed, "written"))
                or digest(original["output"]) != digest(observed["output"])):
            raise ValueError("Grouped replay changed more than the two overwritten incoming peer slots")
        seal["grouped_initial"] = dict(stock_sha256=digest(initial), positions=selected,
                                       selected_sha256=digest(initial[selected]))
    return seal


def certify_block10_capture(run, predecessor, original, checkpoint, *, payload_dir=None):
    from assess_grouped_first_qkv_intervention import assess_block6_position52

    trace = assess_block6_position52(run, original)
    prior = assess_block6_position52(predecessor, original)
    if any(trace[key] != prior[key] for key in (
            "recurrence_receipts", "position52_full_logits_exact", "different_logit_positions",
            "changed_solo_logit_positions", "position52_decoder_differences")):
        raise ValueError("Passive Block 10 capture altered the graded Block 6 replay")
    for relative in ("solo-trace-score.json", "peer-bracket.json"):
        if (read(run / "observer/forced-mode" / relative)
                != read(predecessor / "observer/forced-mode" / relative)):
            raise ValueError("Passive Block 10 capture changed a full-logit hash or the stock bracket")
    packed = certify_packed(run, trace, checkpoint, layers=(10,), payload_dir=payload_dir)
    if payload_dir is not None:
        with (payload_dir / "certificate.json").open("x") as stream:
            json.dump(packed, stream)
    return dict(run=run.name, predecessor=predecessor.name, restored_stream=trace["restored_stream"],
                stock_bracket_exact=True, peer_full_logit_rows_exact=16, block10_native_packet_frozen=True,
                packed=packed["results"],
                convolution=certify(run, trace, checkpoint, layers=(10,))["results"])


def bind_block10_position52(run, native_proof, payload_dir):
    """Recover the certified rank-0 recurrence row from its byte-identical grouped control."""
    result = next(cell for cell in native_proof["ranks"] if cell["rank"] == 0)
    recurrence = result["recurrence"]
    if (result["run"] != run.name or result["layer"] != 10 or not native_proof["restored_stream"]["done"]
            or not recurrence["stock_reproduced"] or not recurrence["peers_exact"]
            or any(recurrence["corrected_different_words"]) or recurrence["corrected_state_different_words"]
            or recurrence["position52_different_stock_words"] != {"solo": 16, "grouped": 0}):
        raise ValueError("Block 10 position 52 requires the independently replayed grouped reference")
    root = run / "observer/forced-mode"
    frames = {}
    packet_hashes = {}
    for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
        name = f"{prefix}first-decode-panel-gdn10-recurrence-position-49-rank-0.pt"
        packet = torch.load(BytesIO(private_bytes(root / name, 18 * 1024**2)), weights_only=True)
        row = read(root / f"{prefix}first-decode-panel-decoder-position-52-rank-0.json")
        value = packet["output"][0, 3].flatten().contiguous()
        if ((packet["position"], packet["rank"], packet["rows"]) != (49, 0, rows)
                or (row["position"], row["rank"], row["native_rows"], row["index"]) != (52, 0, rows, 3)
                or value.dtype != torch.bfloat16 or value.numel() != 2048
                or digest(value) != row["boundaries"]["gdn10.recurrent"]["sha256"]):
            raise ValueError("Block 10 recurrence lost the authenticated position 52 row")
        ordered = [packet["slots"].index(index) for owner in packet["indices"] for index in owner]
        frames[arm] = value
        packet_hashes[arm] = dict(operands={k: digest(v) for k, v in packet["operands"].items()},
                                 initial=digest(packet["initial"][ordered]),
                                 written=digest(packet["written"][ordered]), output=digest(packet["output"]))
    reference = frames["grouped"]
    changed = (frames["solo"].view(torch.int16) != reference.view(torch.int16)).nonzero().flatten().tolist()
    if len(changed) != 16 or set(recurrence["position52_canonical_sha256"].values()) != {digest(reference)}:
        raise ValueError("Block 10 grouped stock does not match the native canonical replay")
    name = "gdn10-recurrent-position-52-rank-0.bf16"
    fd = os.open(payload_dir / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(reference.view(torch.uint8).numpy().tobytes())
    return dict(run=run.name, position=52, layer=10, rank=0, coordinate=changed, packet_sha256=packet_hashes,
                payload=name, reference_sha256=digest(reference),
                stock_sha256={arm: digest(value) for arm, value in frames.items()})


def seal_block21_grouped_after_hc19(before, after, seal):
    """Authenticate the new position 52 packet while preserving all other rows."""
    old_root, new_root = [run / "observer/forced-mode" for run in (before, after)]
    fixed = [0, 1, 2, 4, 5, 6, 7]

    def logical(packet, name):
        slots = [packet["slots"].index(i) for owner in packet["indices"] for i in owner]
        return packet[name][slots]

    projection_hashes = {}
    for rank in (0, 1):
        marker = f"hc19-packed-r{rank}-causal"
        cell = read(new_root / f"{marker}-certificate.json")
        receipt = read(new_root / f"first-decode-panel-{marker}-position-52-rank-{rank}.json")
        if receipt != dict(position=52, rank=rank, rows=8, index=3, coordinates=[180],
                           effective_sha256=cell["payload"]["reference_sha256"], unchanged_rows=True):
            raise ValueError("Block 21 packet has no authenticated Block 19 change")
        projection_hashes[str(rank)] = receipt["effective_sha256"]
        name = f"first-decode-panel-gdn21-recurrence-position-49-rank-{rank}.pt"
        old, new = [torch.load(BytesIO(private_bytes(root / name, 18 * 1024**2)), weights_only=True)
                    for root in (old_root, new_root)]
        if ((new["position"], new["rank"], new["rows"], new["counts"]) != (49, rank, 8, [1, 1])
                or any(old[k] != new[k] for k in ("position", "rank", "rows", "counts", "strides", "beta_scale"))
                or old["state_stride"][1:] != new["state_stride"][1:]
                or old["operands"].keys() != new["operands"].keys()
                or digest(logical(old, "initial")) != digest(logical(new, "initial"))
                or digest(logical(old, "written")[fixed]) != digest(logical(new, "written")[fixed])
                or digest(old["output"][0, fixed]) != digest(new["output"][0, fixed])):
            raise ValueError("Block 21 grouped replay changed frozen state or output rows")
        for key, value in old["operands"].items():
            current = new["operands"][key]
            if key not in ("A_log", "dt_bias"):
                value, current = value.reshape(8, -1)[fixed], current.reshape(8, -1)[fixed]
            if digest(value) != digest(current):
                raise ValueError(f"Block 21 grouped replay changed a frozen {key} operand")
    return dict(seal, grouped_after_hc19=dict(
        run=after.name, projection_sha256=projection_hashes,
        packet_sha256=dict(operands={k: digest(v) for k, v in new["operands"].items()},
                           initial=digest(logical(new, "initial")), written=digest(logical(new, "written")),
                           output=digest(new["output"])),
    ))


def seal_block21_outside_position52(run, trace):
    """Seal the authenticated recurrence rows outside a later position 52 intervention."""
    if (trace["run"] != run.name or not trace["stock_bracket_exact"]
            or trace["peer_full_logit_rows_exact"] != 16 or not trace["restored_stream"]["done"]
            or len(trace["prefill_head_receipts"]) != 4):
        raise ValueError("Scoped Block 21 seal requires the fully graded predecessor")
    root = run / "observer/forced-mode"
    old = read(root / "gdn21-successor-recurrent-causal.json")
    arms = {}
    for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
        name = f"{prefix}first-decode-panel-gdn21-recurrence-position-49-rank-1.pt"
        packet = torch.load(BytesIO(private_bytes(root / name, 18 * 1024**2)), weights_only=True)
        receipt = read(root / f"gdn21-successor-recurrent-{arm}.json")
        fixed = [i for i in range(rows) if i != 3]
        initial = list(range(rows)) if rows == 4 else [0, 1, 2, 3, 4, 7]
        logical = [packet["slots"].index(i) for owner in packet["indices"] for i in owner]
        if ((packet["position"], packet["rank"], packet["rows"], packet["counts"]) != (49, 1, rows, [1] * (rows // 4))
                or digest(packet["output"][0, 2]) != old["stock_sha256"][arm]
                or digest(packet["written"][logical]) != receipt["state_writes_sha256"]):
            raise ValueError("Scoped Block 21 seal lost the authenticated earlier recurrence")
        arms[arm] = dict(
            operands={k: digest(v if k in ("A_log", "dt_bias") else v.reshape(rows, -1)[fixed])
                      for k, v in packet["operands"].items()},
            initial=digest(packet["initial"][[logical[i] for i in initial]]),
            written=digest(packet["written"][[logical[i] for i in fixed]]),
            output=digest(packet["output"][:, fixed]),
            state_inner_stride=list(packet["state_stride"][1:]),
            operand_strides={k: list(v) for k, v in packet["strides"].items()},
            beta_scale=packet["beta_scale"],
        )
    return dict(run=run.name, position=52, layer=21, rank=1, arms=arms)


def certify_block21_raw_projection(run, trace, checkpoint):
    """Compare raw packed projection with its reference before existing replay hooks."""
    if (trace["run"] != run.name or not trace["restored_stream"]["done"]
            or not trace["stock_bracket_exact"] or trace["peer_full_logit_rows_exact"] != 16
            or len(trace["block20_receipts"]) != 2):
        raise ValueError("Block 21 projection requires the graded Block 20 intervention")
    root = run / "observer/forced-mode"
    ranks = {}
    for rank in (0, 1):
        weight = checkpoint_weight(checkpoint, rank, 21)
        arms = {}
        frames = {}
        for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
            name = f"{prefix}first-decode-panel-gdn-packed-operands-layer-21-position-49-rank-{rank}.pt"
            frame = torch.load(BytesIO(private_bytes(root / name, 128 * 1024)), weights_only=True)
            if ((frame["layer"], frame["rank"], frame["rows"], frame["position"]) != (21, rank, rows, 49)
                    or frame["weight_sha256"] != digest(weight)):
                raise ValueError("Block 21 projection frame changed its live identity")
            for i in range(4):
                row = read(root / f"{prefix}first-decode-panel-decoder-position-{49+i}-rank-{rank}.json")
                if (digest(frame["input"][i]) != row["boundaries"]["layer21.attention_input"]["sha256"]
                        or digest(frame["output"][i]) != row["boundaries"]["gdn21.qkvz_raw"]["sha256"]):
                    raise ValueError("Block 21 raw projection no longer matches the live trace")
            reference, proof = certify_tiled_fp64_bf16_projection(frame["input"], weight)
            words = sum(tile["fp64_interval_certified"] + tile["exact_rational_checks"] for tile in proof)
            if words != reference.numel():
                raise ValueError("Block 21 projection certificate did not cover the entire wave")
            frames[arm] = frame["input"]
            arms[arm] = dict(certified_words=words, rows=[
                dict(position=49+i, raw_sha256=digest(raw), reference_sha256=digest(exact),
                     stock_vs_reference=(raw.view(torch.int16) != exact.view(torch.int16)).nonzero().flatten().tolist())
                for i, (raw, exact) in enumerate(zip(frame["output"], reference, strict=True))
            ])
        ranks[rank] = dict(inputs_exact=not mismatch(frames["solo"], frames["grouped"]),
                           weight_sha256=digest(weight), **arms)
    return dict(run=run.name, restored_stream=trace["restored_stream"], ranks=ranks,
                stock_bracket_exact=True, peer_full_logit_rows_exact=16)


def replay_block21_history_factors(run, trace, checkpoint):
    """Test position 50 and 51 convolution history contributions independently."""
    if (trace["run"] != run.name or not trace["restored_stream"]["done"]
            or trace["peer_full_logit_rows_exact"] != 16 or not trace["stock_bracket_exact"]
            or len(trace["block20_receipts"]) != 2
            or trace["position52_decoder_differences"]["1"][:1] != ["exit.21"]
            or torch.cuda.device_count() != 1):
        raise ValueError("Block 21 history replay requires the graded position 52 witness and one pinned GPU")
    root = run / "observer/forced-mode"
    rank = 1
    weight = convolution_weight(checkpoint, rank, 21)
    frames = {arm: capture(root, 21, rank, arm, weight, with_frame=True) for arm in ("solo", "grouped")}
    solo, grouped = (frames[arm]["output"][:4] for arm in ("solo", "grouped"))
    changed = [(a.view(torch.int16) != b.view(torch.int16)).nonzero().flatten().tolist()
               for a, b in zip(solo, grouped, strict=True)]
    if [len(row) for row in changed] != [0, 1, 1, 0]:
        raise ValueError("Block 21 history replay changed the authenticated discrepancy")
    controls = {}
    for label, offsets in (("unchanged", ()), ("position50", (1,)), ("position51", (2,)), ("both", (1, 2))):
        replacement = grouped.clone()
        for offset in offsets:
            replacement[offset].copy_(solo[offset])
        controls[label] = replay_panel_recurrence(
            root, rank, frames, {"solo": solo, "grouped": replacement}, layer=21,
        )
    if controls["unchanged"]["stock_different_words"] != controls["unchanged"]["corrected_different_words"]:
        raise ValueError("No-op Block 21 recurrence control failed")
    return dict(run=run.name, layer=21, rank=rank, changed_convolution_words=changed,
                reference="observed stock solo convolution operands", controls=controls)



def replay_single_recurrent_operand_factor(run, trace, checkpoint, *, layer, slot_sensitivity=False, observed_slot7=None):
    """Test one isolated convolution output word in the reproduced native recurrence."""
    if slot_sensitivity and (layer not in (32, 36) or (layer == 36 and observed_slot7 is None)):
        raise ValueError("Slot sensitivity requires an authenticated Block 32 or observed Block 36 witness")
    rank = 1
    operand, coordinate = {32: ("k", 18), 36: ("q", 755)}[layer]
    if (trace["run"] != run.name or not trace["restored_stream"]["done"]
            or trace["peer_full_logit_rows_exact"] != 16 or not trace["stock_bracket_exact"]
            or torch.cuda.device_count() != 1):
        raise ValueError(f"Block {layer} recurrence requires the graded witness and one pinned GPU")
    evidence = trace[f"gdn{layer}_recurrence"]["49"]["1"]["exact"]
    if not (evidence["entry_recurrent"] and all(evidence["output"][:3]) and not evidence["output"][3]
            and evidence["operands"][operand] == [True, True, True, False]
            and all(all(rows) for key, rows in evidence["operands"].items() if key != operand)):
        raise ValueError(f"Block {layer} does not have an isolated {operand} operand difference")
    root = run / "observer/forced-mode"
    weight = convolution_weight(checkpoint, rank, layer)
    frames = {arm: capture(root, layer, rank, arm, weight, with_frame=True) for arm in ("solo", "grouped")}
    solo, grouped = (frames[arm]["output"][:4] for arm in ("solo", "grouped"))
    changes = [(a.view(torch.int16) != b.view(torch.int16)).nonzero().flatten().tolist()
               for a, b in zip(solo, grouped, strict=True)]
    packet = torch.load(BytesIO(private_bytes(
        root / f"first-decode-panel-gdn{layer}-recurrence-position-49-rank-{rank}.pt", 18 * 1024**2,
    )), weights_only=True)
    query_width = packet["operands"]["q"][0, 0].numel()
    packed_coordinate = coordinate + (query_width if operand == "k" else 0)
    if changes != [[], [], [], [packed_coordinate]]:
        raise ValueError(f"Block {layer} convolution output changed outside the isolated {operand} coordinate")
    negative = replay_panel_recurrence(
        root, rank, frames, {"solo": solo, "grouped": grouped}, layer=layer, slot_sensitivity=slot_sensitivity,
        observed_slot7=observed_slot7,
    )
    if negative["stock_different_words"] != negative["corrected_different_words"]:
        raise ValueError(f"Block {layer} native no-op replay failed")
    replacement = grouped.clone()
    replacement[3, packed_coordinate] = solo[3, packed_coordinate]
    corrected = replay_panel_recurrence(
        root, rank, frames, {"solo": solo, "grouped": replacement}, layer=layer, slot_sensitivity=slot_sensitivity,
        observed_slot7=observed_slot7,
    )
    return dict(run=run.name, layer=layer, rank=rank, position=52, packed_coordinate=packed_coordinate,
                operand=operand, **{f"{operand}_coordinate": coordinate},
                controls={"unchanged": negative, f"matched_{operand}": corrected})


def bind_block21_history_replay(run, proof, payload_dir):
    """Seal the two witnessed K rows and the expected native state transition."""
    final = proof["controls"]["both"]
    if ((proof["run"], proof["layer"], proof["rank"], proof["changed_convolution_words"])
            != (run.name, 21, 1, [[], [1910], [1910], []])
            or not final["stock_reproduced"] or not final["peers_exact"]
            or any(final["corrected_different_words"]) or final["corrected_state_different_words"]):
        raise ValueError("Native history binding requires the exact two-factor replay")
    root = run / "observer/forced-mode"
    packets = {}
    for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
        path = root / f"{prefix}first-decode-panel-gdn21-recurrence-position-49-rank-1.pt"
        packet = torch.load(BytesIO(private_bytes(path, 18 * 1024**2)), weights_only=True)
        if ((packet["position"], packet["rank"], packet["rows"], packet["counts"])
                != (49, 1, rows, [1] * (rows // 4)) or packet["operands"]["k"].shape[:2] != (1, rows)):
            raise ValueError("Block 21 matched K packet lost its first-wave geometry")
        packets[arm] = packet

    def slots(packet, name):
        ordered = [packet["slots"].index(i) for owner in packet["indices"] for i in owner]
        return packet[name][ordered]

    solo, grouped = packets.values()
    if (digest(slots(solo, "initial")[0]) != digest(slots(grouped, "initial")[0])
            or any(mismatch(solo["operands"][key][:, :4], grouped["operands"][key][:, :4])
                   for key in ("q", "v"))):
        raise ValueError("Block 21 history witnessed an additional Q, V, or entry state factor")
    keys = solo["operands"]["k"][0, 1:3].contiguous()
    native_grouped = grouped["operands"]["k"][0, 1:3].reshape(2, -1)
    coordinates = [
        (a.view(torch.int16) != b.view(torch.int16)).nonzero().flatten().tolist()
        for a, b in zip(keys.reshape(2, -1), native_grouped, strict=True)
    ]
    if ([len(row) for row in coordinates] != [1, 1]
            or any(row[0] + solo["operands"]["q"][0, 0].numel() != 1910 for row in coordinates)):
        raise ValueError("Block 21 K payload escaped the tested history coordinates")
    name = "gdn21-position50-51-canonical-k.bf16"
    fd = os.open(payload_dir / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(keys.view(torch.uint8).numpy().tobytes())

    arms = {}
    for arm, packet in packets.items():
        owners = packet["rows"] // 4
        selected = list(range(4)) if owners == 1 else [0, 1, 2, 3, 4, 7]
        wrote = torch.cat((slots(solo, "written"), slots(packet, "written")[4:]))
        output = torch.cat((solo["output"], packet["output"][:, 4:]), dim=1)
        arms[arm] = dict(
            operands={key: digest(value) for key, value in packet["operands"].items()},
            initial=digest(slots(packet, "initial")[selected]),
            strides={key: list(value) for key, value in packet["strides"].items()},
            state_inner_stride=list(packet["state_stride"][1:]), beta_scale=packet["beta_scale"],
            written=digest(wrote), output=digest(output),
        )
    return dict(run=run.name, rank=1, layer=21, positions=[50, 51], coordinates=coordinates,
                payload=name, reference_sha256=digest(keys), arms=arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("run", "trace", "checkpoint"):
        parser.add_argument(argument, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--native-rank", type=int, choices=(0, 1))
    mode.add_argument("--packed", action="store_true")
    mode.add_argument("--block21-history-factors", action="store_true")
    mode.add_argument("--block32-history-factor", action="store_true")
    mode.add_argument("--block32-slot-sensitivity", action="store_true")
    mode.add_argument("--block36-history-factor", action="store_true")
    mode.add_argument("--bind-block21-successor", nargs=2, type=Path, metavar=("NATIVE_RUN", "NATIVE_PROOF"))
    mode.add_argument("--bind-block6-position52", nargs=2, type=Path, metavar=("NATIVE_RUN", "NATIVE_PROOF"))
    parser.add_argument("--payload-dir", type=Path)
    block_reference = parser.add_mutually_exclusive_group()
    block_reference.add_argument("--block6-reference", type=Path)
    block_reference.add_argument("--block10-reference", type=Path)
    block_reference.add_argument("--block21-reference", type=Path)
    parser.add_argument("--observed-slot7", type=Path)
    args = parser.parse_args()
    observed_slot7 = None
    if args.observed_slot7 is not None:
        if not (args.block32_slot_sensitivity or args.block36_history_factor):
            parser.error("--observed-slot7 requires --block32-slot-sensitivity or --block36-history-factor")
        packet = torch.load(BytesIO(private_bytes(args.observed_slot7, 2 * 1024**2)), weights_only=True)
        observed_slot7 = packet["slot7"]
        if packet["native_read_slots"] != [0, 4] or digest(observed_slot7) != packet["initial_slots"][7]:
            raise ValueError("Observed alternate slot lost its authenticated logical identity")

    torch.set_num_threads(2)
    trace = json.loads(args.trace.read_text())
    if args.block21_history_factors:
        result = replay_block21_history_factors(args.run, trace, args.checkpoint)
    elif args.block32_history_factor or args.block32_slot_sensitivity or args.block36_history_factor:
        result = replay_single_recurrent_operand_factor(
            args.run, trace, args.checkpoint, layer=36 if args.block36_history_factor else 32,
            slot_sensitivity=args.block32_slot_sensitivity or observed_slot7 is not None,
            observed_slot7=observed_slot7,
        )
    elif args.bind_block6_position52:
        native_run, proof = args.bind_block6_position52
        result = bind_block6_position52(args.run, trace, native_run, read(proof), args.payload_dir)
    elif args.bind_block21_successor:
        native_run, proof = args.bind_block21_successor
        result = bind_block21_successor(args.run, trace, native_run, read(proof), args.payload_dir)
    elif args.native_rank is not None:
        result = native_factorial(args.run, trace, args.checkpoint, args.native_rank,
                                  block6_reference=args.block6_reference, block10_reference=args.block10_reference,
                                  block21_reference=args.block21_reference, payload_dir=args.payload_dir)
    elif args.packed:
        result = certify_packed(args.run, trace, args.checkpoint, payload_dir=args.payload_dir)
    else:
        result = certify(args.run, trace, args.checkpoint)
    print(json.dumps(result, indent=2))
