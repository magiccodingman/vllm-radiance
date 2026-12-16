"""Grade token 44's native convolution influence on token 45 and later state."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_heldout_token45_producer import assess as assess_producer, read_state, read_writer
from assess_successor_stock_holdout import read
from replay_qkvz_family import sha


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



def assess(root, control, prior):
    evidence = assess_producer(root, control)
    previous = read(prior)
    previous_observer = prior.parent.parent / "panel-1/observer"
    previous_placements, _ = assessed_placements(previous_observer)
    observer = root / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    certificate = read(observer / "token44-convolution.manifest")
    results = {}
    for rank, arms in evidence["ranks"].items():
        cases = []
        old = previous["producer"]["ranks"][str(rank)]
        solo_history, solo_state = read_state(observer, rank, *placements[0][:2])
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
            cases.append(dict(
                block4_recurrent_read=recurrent_read_coordinate(observer, rank, writer, step, slot),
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
        results[rank] = cases
    return dict(ranks=results, producer=evidence, restored_stream=evidence["restored_stream"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "control", "prior"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(**vars(args)), indent=2))
