"""Compare live recurrent entry reads with a sealed repaired verifier run."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_heldout_dictionary_block2_split_apply import assess as assess_predecessor
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_successor_stock_holdout import read
from replay_qkvz_family import sha


FIELDS = {"q", "k", "v", "a", "b", "decay", "bias"}


def words(tensor):
    dtype = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[tensor.dtype]
    return tensor.contiguous().view(dtype)


def assess(root, stock, checkpoint, frontier, split, repaired):
    previous = assess_predecessor(root, stock, checkpoint, frontier, split)
    frozen = read(repaired)
    for rank, cases in previous["ranks"].items():
        for case, old in zip(cases, frozen["ranks"][str(rank)], strict=True):
            # The physical ordinals and state coordinates are recorded separately.
            fields = ("control_step", "rows", "slot", "differences_vs_solo",
                      "accepted_wire_exact_vs_solo", "target_logits_sha256")
            if any(case[key] != old[key] for key in fields):
                raise ValueError("recurrent capture changed a frozen numerical boundary or verifier result")
        if not all(case["frozen_native_state_exact"] for case in cases[:2]):
            raise ValueError("recurrent capture lost frozen state in the causal pair")
    observer = root / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    result = []
    for step, slot, rows in placements:
        name = observer / f"dictionary-gdn2-recurrent-step-{step:03}"
        entry = read(name.with_suffix(".json"))
        conv_read = read(observer / f"dictionary-gdn2-history-step-{step:03}.json")
        payload = private_bytes(name.with_suffix(".pt"), 4 * 1024**2)
        data = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
        if ((entry["step"], entry["slot"], entry["rows"]) != (step, slot, rows)
                or set(data) != FIELDS | {"state"}
                or entry["indices"] != conv_read["indices"]
                or entry["accepted"] != conv_read["window"] + 1
                or entry["selected"] != entry["indices"][entry["accepted"] - 1]
                or not 0 < entry["selected"] < entry["capacity"]
                or sha(data["state"]) != entry["state_sha256"]
                or {field: sha(data[field]) for field in FIELDS} != entry["operand_sha256"]):
            raise ValueError("unverified recurrent read coordinates or raw operands")
        packed = torch.cat([data[key].flatten(1) for key in ("q", "k", "v")], dim=1)
        for site, value in (("gdn.conv", packed), ("gdn.a", data["a"]), ("gdn.b", data["b"])):
            if [sha(row) for row in value] != fingerprint(observer, 0, step, slot, site):
                raise ValueError(f"recurrent operand does not match the independent {site} trace")
        if not bool(torch.isfinite(data["state"]).all()):
            raise ValueError("recurrent read contains nonfinite state")
        if not result:
            solo = data
        equal = {field: sha(solo[field]) == sha(data[field]) for field in sorted(FIELDS)}
        state_delta = (words(solo["state"]) != words(data["state"])).flatten(1)
        result.append(dict(
            receipt=entry, operands_exact_vs_solo=equal, state_dtype=str(data["state"].dtype),
            state_shape=list(data["state"].shape),
            state_words_different_by_head=state_delta.count_nonzero(dim=1).tolist(),
            state_max_abs_delta=float((solo["state"].double() - data["state"].double()).abs().max()),
        ))
    def consumed_history(step):
        name = observer / f"dictionary-gdn2-history-step-{step:03}"
        entry = read(name.with_suffix(".json"))
        payload = private_bytes(name.with_suffix(".raw"), 4096 * 6 * 2, size=4096 * 6 * 2)
        full = torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).reshape(4096, 6)
        window = entry["window"]
        history = full[:, window:window + 3]
        if sha(history) != entry["history_sha256"]:
            raise ValueError("consumed convolution history failed authentication")
        return history

    left, right = [consumed_history(step) for step, _, _ in placements[:2]]
    q_heads, head_width = solo["q"].shape[1:]
    value_heads = solo["v"].shape[1]
    if value_heads % q_heads or solo["k"].shape[1:] != solo["q"].shape[1:]:
        raise ValueError("unexpected grouped query/key head geometry")
    width = q_heads * head_width
    head_map = []
    for channel, offset in torch.nonzero(words(left) != words(right)).tolist():
        projection = "q" if channel < width else "k" if channel < 2 * width else "v"
        projection_index = ("q", "k", "v").index(projection)
        head = (channel - projection_index * width) // head_width
        head_map.append(dict(channel=channel, history_offset=offset, projection=projection, head=head,
                             associated_state_heads=[h for h in range(value_heads)
                                                     if (h if projection == "v" else h // (value_heads // q_heads)) == head]))
    return dict(recurrent_reads=result, history_word_head_map=head_map, predecessor=previous,
                restored_stream=previous["restored_stream"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "stock", "checkpoint", "frontier", "split", "repaired"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.stock, args.checkpoint, args.frontier, args.split, args.repaired), indent=2))
