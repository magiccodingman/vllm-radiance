"""Grade token 44's native convolution influence on token 45 and later state."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path

import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_heldout_token45_producer import assess as assess_producer, read_state, read_writer
from assess_successor_stock_holdout import read
from replay_qkvz_family import checkpoint_weight, sha


def recurrent_read_coordinate(observer, rank, writer, step, slot):
    producer = read(observer / f"packet-rank-{rank}-step-{writer:03}.json")
    consumer = read(observer / f"packet-rank-{rank}-step-{step:03}.json")
    state = read(observer / f"dictionary-gdn4-state-rank-{rank}-step-{step:03}.json")
    owner_slot = producer["owners"].index(consumer["owners"][slot])
    start, stop = producer["query_starts"][owner_slot:owner_slot + 2]
    previous = producer["positions"][start:stop]
    next_position = consumer["positions"][consumer["query_starts"][slot]]
    accepted = state["accepted"]
    if (writer + 1 != step or len(previous) != 4
            or not 1 <= accepted <= len(previous) or previous[accepted - 1] + 1 != next_position):
        raise ValueError("block-four recurrent read does not follow the matched accepted history")
    return dict(producer_step=writer, producer_positions=previous,
                accepted_position=previous[accepted - 1], consumer_position=next_position,
                consumer_native_slot=state["indices"][accepted - 1])



def read_convolution(observer, rank, step, slot):
    stem = observer / f"dictionary-gdn4-conv-rank-{rank}-step-{step:03}"
    meta = read(stem.with_suffix(".json"))
    frame = torch.load(BytesIO(private_bytes(stem.with_suffix(".pt"), 128 * 1024)),
                       map_location="cpu", weights_only=True)
    if ((meta["rank"], meta["step"], meta["slot"]) != (rank, step, slot)
            or {name: sha(tensor) for name, tensor in frame.items()} != meta["hashes"]
            or frame["history"].shape != (4096, 3)
            or any(frame[name].shape != (2, 4096) for name in ("input", "output"))
            or any(tensor.dtype != torch.bfloat16 for tensor in frame.values())):
        raise ValueError("block-four convolution receipt failed integrity or ownership")
    return meta, frame


def convolution_differences(meta, frame, solo_meta, solo, writer, rank):
    width = meta["key_width"]
    if (width != solo_meta["key_width"] or meta["accepted"] != solo_meta["accepted"]
            or meta["weight_sha256"] != solo_meta["weight_sha256"]):
        raise ValueError("block-four convolution comparison changed geometry or weights")
    output = frame["output"]
    ranges = {"q": slice(0, width), "k": slice(width, 2 * width), "v": slice(2 * width, None)}
    for name, columns in ranges.items():
        if [sha(row[columns]) for row in output] != writer["operands"][name]:
            raise ValueError("block-four packed convolution output differs from native writer input")
    column_slice = ranges[("k", "v")[rank]]
    start = column_slice.start
    changed = {name: frame[name].view(torch.int16) != solo[name].view(torch.int16)
               for name in frame}
    output_columns = torch.nonzero(changed["output"][1, column_slice]).flatten() + start
    return dict(
        changed_input_counts=changed["input"].sum(dim=1).tolist(),
        changed_output_counts=changed["output"].sum(dim=1).tolist(),
        changed_history_count=int(changed["history"].sum()),
        affected_columns=[dict(column=int(column),
                               changed_projection_positions=[44 + i for i in range(2)
                                                             if changed["input"][i, column]],
                               changed_consumed_history_offsets=torch.nonzero(
                                   changed["history"][column]).flatten().tolist())
                          for column in output_columns],
    )


def read_projection(observer, rank, step, slot, rows):
    stem = observer / f"dictionary-gdn4-projection-rank-{rank}-step-{step:03}"
    meta = read(stem.with_suffix(".json"))
    frame = torch.load(BytesIO(private_bytes(stem.with_suffix(".pt"), 32 * 1024)),
                       map_location="cpu", weights_only=True)["input"]
    if ((meta["rank"], meta["step"], meta["slot"], meta["rows"]) != (rank, step, slot, rows)
            or frame.shape != (2, 2048) or frame.dtype != torch.bfloat16
            or [sha(row) for row in frame] != meta["input_hashes"]):
        raise ValueError("block-four projection receipt failed activation integrity or ownership")
    return meta, frame


def assess(root, control, prior, writer_control=None, operand_replay=False, convolution_origin=False, convolution_replay=False, projection_origin=False, projection_checkpoint=None, projection_plan=None):
    evidence = assess_producer(root, control)
    previous = read(prior)
    previous_observer = prior.parent.parent / "panel-1/observer"
    previous_placements, _ = assessed_placements(previous_observer)
    observer = root / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    certificate = read(observer / "token44-convolution.manifest")
    results = {}
    writer_baseline = read(writer_control)["ranks"] if writer_control is not None else None
    for rank, arms in evidence["ranks"].items():
        cases = []
        old = previous["producer"]["ranks"][str(rank)]
        solo_history, solo_state = read_state(observer, rank, *placements[0][:2])
        solo_writer, solo_conv, solo_projection = None, None, None
        weight = None
        canonical = None
        projection_arms = []
        if projection_checkpoint is not None:
            weight = checkpoint_weight(projection_checkpoint, rank, 4)
            frozen = read(observer / "gdn4-qkv.manifest")[str(rank)]["weight_sha256"]
            if sha(weight) != frozen:
                raise ValueError("block-four projection checkpoint bytes differ from the frozen manifest")
        for index, (layout, arm, baseline) in enumerate(zip(placements, arms, old, strict=True)):
            step, slot, rows = layout
            writer = arm["writer_step"]
            stem = observer / f"dictionary-token45-native-rank-{rank}-step-{writer:03}"
            meta = read(stem.with_suffix(".json"))
            frame = torch.load(BytesIO(private_bytes(stem.with_suffix(".pt"), 256 * 1024)),
                               weights_only=True, map_location="cpu")
            if {name: sha(t) for name, t in frame.items()} != meta["hashes"]:
                raise ValueError("token-44 experiment has invalid native frame integrity")
            if arm["accepted_wire_exact"] != baseline["accepted_wire_exact"]:
                raise ValueError("token-44 experiment changed accepted wire agreement")
            if index < 2 and not arm["frozen_block_zero_coordinates_exact"]:
                raise ValueError("token-44 experiment lost first-pair frozen native coordinates")
            receipt_path = observer / f"dictionary-token44-convolution-apply-step-{writer:03}.json"
            intervention = None
            if rank == 0 and rows == 8:
                intervention = read(receipt_path)
                cell = certificate["placements"][str(slot)]
                if (intervention["step"], intervention["slot"], intervention["columns"],
                        intervention["output_position"], intervention["effective45_sha256"]) != (
                        writer, slot, cell["columns"], 45, sha(frame["output"][1])):
                    raise ValueError("token-44 causal receipt did not bind to the observed token-45 output")
                if (not all(intervention[k] for k in ("shadow_stock_exact", "native_write_exact", "peer_rows_exact"))
                        or sha(frame["input"]) != cell["input_sha256"]
                        or meta["consumed_history_sha256"] != cell["history_sha256"]
                        or sha(frame["weight"]) != certificate["weight_sha256"]):
                    raise ValueError("token-44 native shadow or frozen operand control failed")
            elif rank == 0 and receipt_path.exists():
                raise ValueError("token-44 convolution intervention touched a solo producer")
            if rows == 4 and arm["producer_sites_differ_from_solo"]:
                raise ValueError("token-44 experiment changed the solo repeat producer")
            previous_step, previous_slot, _ = previous_placements[index]
            _, prior_writer, _ = read_writer(previous_observer, rank, previous_step, previous_slot)
            _, actual_writer, _ = read_writer(observer, rank, step, slot)
            if baseline["block4_history_words_different_from_stock"] or baseline["block4_recurrent_words_different_from_stock"]:
                raise ValueError("prior producer state no longer matches the preserved stock read")
            history, state = read_state(observer, rank, step, slot)
            history_changed = history.view(torch.int16) != solo_history.view(torch.int16)
            state_changed = state.view(torch.int32) != solo_state.view(torch.int32)
            history_coordinates = torch.nonzero(history_changed).tolist()
            per_head = state_changed.flatten(1).sum(dim=1).tolist()
            if (len(history_coordinates) != arm["block4_history_words_different_from_solo"]
                    or sum(per_head) != arm["block4_recurrent_words_different_from_solo"]):
                raise ValueError("block-four state disaggregation disagrees with producer totals")
            coordinate = recurrent_read_coordinate(observer, rank, writer, step, slot)
            writer_evidence = None
            if writer_baseline is not None:
                saved = writer_baseline[str(rank)][index]
                if (saved["block4_recurrent_read"] != coordinate
                        or saved["block4_recurrent_words_different_by_head"] != per_head
                        or saved["block4_history_changed_coordinates"] != history_coordinates
                        or saved["raw_logits_exact"] != arm["raw_logits_exact"]
                        or saved["token45_kv_different_from_solo"] != arm["token45_kv_different_from_solo"]):
                    raise ValueError("block-four writer observer did not reproduce the frozen trial")
                control_observer = writer_control.parent.parent / "panel-1/observer"
                saved_history, saved_state = read_state(control_observer, rank, saved["step"], saved["slot"])
                if sha(saved_history) != sha(history) or sha(saved_state) != sha(state):
                    raise ValueError("block-four writer observation changed frozen read bytes")
                logits_name = f"target-verifier-rank-{rank}-step-{step:03}.json"
                stock_logits_name = f"target-verifier-rank-{rank}-step-{saved['step']:03}.json"
                logits = read(observer / logits_name)
                stock_logits = read(control_observer / stock_logits_name)
                if logits["hashes"]["target_logits"] != stock_logits["hashes"]["target_logits"]:
                    raise ValueError("block-four writer observation changed frozen raw logits")
                receipt = read(observer / f"dictionary-gdn4-writer-rank-{rank}-step-{writer:03}.json")
                if (receipt["rank"], receipt["step"], receipt["slot"]) != (rank, writer, slot):
                    raise ValueError("block-four writer receipt belongs to the wrong producer")
                if receipt["indices"][1] != coordinate["consumer_native_slot"]:
                    raise ValueError("block-four producer write index differs from consumer read index")
                if receipt["written"][1]["full"] != sha(state):
                    raise ValueError("block-four producer write bytes differ from the subsequent read")
                if solo_writer is None:
                    solo_writer = receipt
                writer_evidence = dict(
                    accepted_write_matches_read=True,
                    incoming_heads_changed=[i for i, (a, b) in enumerate(zip(
                        receipt["incoming"]["heads"], solo_writer["incoming"]["heads"], strict=True)) if a != b],
                    changed_operands_by_token={name: [44 + i for i, (a, b) in enumerate(zip(
                        values, solo_writer["operands"][name], strict=True)) if a != b]
                        for name, values in receipt["operands"].items()},
                    changed_output_heads_by_token=[[i for i, (a, b) in enumerate(zip(
                        a_frame["heads"], b_frame["heads"], strict=True)) if a != b]
                        for a_frame, b_frame in zip(receipt["written"], solo_writer["written"], strict=True)],
                )
            replay_evidence = None
            if operand_replay:
                if writer_evidence is None:
                    raise ValueError("operand replay requires frozen writer grading")
                replay_path = observer / f"dictionary-gdn4-operand-replay-rank-{rank}-step-{writer:03}.json"
                if rows == 8:
                    replay_evidence = read(replay_path)
                    name = ("k", "v")[rank]
                    if (replay_evidence["operand"] != name or replay_evidence["position"] != 45
                            or replay_evidence["solo_operand_sha256"] != solo_writer["operands"][name][1]
                            or replay_evidence["solo_write_sha256"] != solo_writer["written"][1]["full"]
                            or replay_evidence["corrected_write_matches_solo"] != (
                                replay_evidence["corrected_write_sha256"] == replay_evidence["solo_write_sha256"])
                            or not replay_evidence["shadow_stock_exact"]
                            or not replay_evidence["peer_and_predecessor_exact"]):
                        raise ValueError("compact replay lost its matched stock or solo controls")
                elif replay_path.exists():
                    raise ValueError("compact replay unexpectedly modified a solo arm")
            conv_evidence = None
            if convolution_origin:
                if writer_evidence is None:
                    raise ValueError("convolution origin requires frozen writer grading")
                conv_meta, conv_frame = read_convolution(observer, rank, writer, slot)
                if solo_conv is None:
                    solo_conv = conv_meta, conv_frame
                conv_evidence = convolution_differences(conv_meta, conv_frame, *solo_conv, receipt, rank)
            conv_replay = None
            if convolution_replay:
                if conv_evidence is None:
                    raise ValueError("convolution replay requires authenticated boundary captures")
                path = observer / f"dictionary-gdn4-conv-replay-rank-{rank}-step-{writer:03}.json"
                if rows == 8:
                    conv_replay = read(path)
                    columns = [entry["column"] for entry in conv_evidence["affected_columns"]]
                    if (columns != [conv_replay["column"]] or conv_replay["position"] != 44
                            or conv_replay["stock45_sha256"] != sha(conv_frame["output"][1])
                            or conv_replay["solo45_sha256"] != sha(solo_conv[1]["output"][1])
                            or not conv_replay["shadow_stock_exact"] or not conv_replay["peer_and_predecessor_exact"]):
                        raise ValueError("block-four convolution replay did not bind to the frozen operands")
                    conv_replay["counterfactual45_matches_solo"] = (
                        conv_replay["counterfactual45_sha256"] == conv_replay["solo45_sha256"])
                elif path.exists():
                    raise ValueError("block-four convolution replay touched a solo producer")
            projection = None
            if projection_origin:
                if conv_evidence is None:
                    raise ValueError("projection grading requires authenticated convolution inputs")
                proj_meta, proj_frame = read_projection(observer, rank, writer, slot, rows)
                if proj_meta["qkv_hashes"] != [sha(row) for row in conv_frame["input"]]:
                    raise ValueError("block-four projection output does not match native convolution inputs")
                if solo_projection is None:
                    solo_projection = proj_meta, proj_frame
                baseline_meta, baseline_input = solo_projection
                storage_shared = proj_meta["weight_pointer"] == baseline_meta["weight_pointer"]
                layout_shared = all(proj_meta[k] == baseline_meta[k] for k in (
                    "inputs_stride", "weight_stride", "output_stride"))
                if not storage_shared or not layout_shared:
                    raise ValueError("block-four projection changed its resident weight or inner layout")
                projection = dict(
                    weight_storage_shared=storage_shared,
                    inner_layout_shared=layout_shared,
                    changed_input_words=(proj_frame.view(torch.int16) != baseline_input.view(
                        torch.int16)).sum(dim=1).tolist(),
                    qkv_output_matches_conv_input=True,
                )
                if weight is not None:
                    from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection

                    if any(projection["changed_input_words"]):
                        raise ValueError("canonical comparison requires equal focal operands")
                    oracle, _ = certify_tiled_fp64_bf16_projection(proj_frame, weight[:4096])
                    if canonical is None:
                        canonical = oracle
                        if sha(canonical[0]) == sha(canonical[1]) or sha(proj_frame[0]) == sha(proj_frame[1]):
                            raise ValueError("the token-44/45 negative control is degenerate")
                    if sha(oracle) != sha(canonical):
                        raise ValueError("certified full-width QKV differs on matched inputs")
                    stock_qkv = conv_frame["input"]
                    stock_words, exact_words = stock_qkv.view(torch.int16), oracle.view(torch.int16)
                    columns = [entry["column"] for entry in conv_evidence["affected_columns"]]
                    projection["reference"] = dict(
                        checkpoint_weight_sha256=frozen,
                        qkv_sha256=sha(oracle),
                        changed_words_by_token=(stock_words != exact_words).sum(dim=1).tolist(),
                        changed_words_by_section={
                            name: (stock_words[:, lo:hi] != exact_words[:, lo:hi]).sum(dim=1).tolist()
                            for name, lo, hi in (("q", 0, 1024), ("k", 1024, 2048), ("v", 2048, 4096))
                        },
                        affected_columns=columns,
                        exact_token44_bf16_words=oracle[0, columns].view(torch.uint16).tolist(),
                        stock_token44_bf16_words=stock_qkv[0, columns].view(torch.uint16).tolist(),
                        wrong_position_digest_rejected=sha(oracle.flip(0)) != sha(canonical),
                    )
                    projection_arms.append(dict(step=writer, slot=slot, rows=rows,
                                                input_sha256=sha(proj_frame), stock_qkv_sha256=sha(stock_qkv)))
            cases.append(dict(
                **({"block4_projection_origin": projection} if projection is not None else {}),
                **({"block4_convolution_replay": conv_replay} if conv_replay is not None else {}),
                **({"block4_convolution_origin": conv_evidence} if conv_evidence is not None else {}),
                **({"block4_operand_replay": replay_evidence} if replay_evidence is not None else {}),
                **({"block4_recurrent_writer": writer_evidence} if writer_evidence is not None else {}),
                block4_recurrent_read=coordinate,
                block4_history_changed_coordinates=history_coordinates,
                block4_recurrent_words_different_by_head=per_head,
                step=step, slot=slot, rows=rows, writer_step=writer, intervention=intervention,
                token45_cache_changed_vs_previous=[name for name in ("key_sha256", "value_sha256")
                                                   if actual_writer[name] != prior_writer[name]],
                token45_kv_different_from_solo=arm["token45_kv_different_from_solo"],
                block4_history_words_different_from_previous=arm["block4_history_words_different_from_stock"],
                block4_recurrent_words_different_from_previous=arm["block4_recurrent_words_different_from_stock"],
                block4_history_words_different_from_solo=arm["block4_history_words_different_from_solo"],
                block4_recurrent_words_different_from_solo=arm["block4_recurrent_words_different_from_solo"],
                frozen_block_zero_coordinates_exact=arm["frozen_block_zero_coordinates_exact"],
                accepted_wire_exact=arm["accepted_wire_exact"], raw_logits_exact=arm["raw_logits_exact"],
            ))
        if projection_plan is not None:
            if canonical is None or len(projection_arms) != 4:
                raise ValueError("projection plan requires four certified placement receipts")
            plan = dict(rank=rank, positions=[44, 45], checkpoint_weight_sha256=frozen,
                        canonical_sha256=sha(canonical), arms=projection_arms)
            for suffix, payload in (("raw", canonical.contiguous().view(torch.uint8).numpy().tobytes()),
                                    ("json", json.dumps(plan, sort_keys=True).encode())):
                path = projection_plan / f"block4-canonical-rank{rank}.{suffix}"
                with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
                    stream.write(payload)
        results[rank] = cases
    return dict(ranks=results, producer=evidence, restored_stream=evidence["restored_stream"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "control", "prior"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--writer-control", type=Path)
    parser.add_argument("--operand-replay", action="store_true")
    parser.add_argument("--convolution-origin", action="store_true")
    parser.add_argument("--convolution-replay", action="store_true")
    parser.add_argument("--projection-origin", action="store_true")
    parser.add_argument("--projection-checkpoint", type=Path)
    parser.add_argument("--projection-plan", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(**vars(args)), indent=2))
