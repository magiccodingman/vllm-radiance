"""Separate token-45 convolution input, history, and recurrent reads."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path

import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_heldout_token45_producer import assess as assess_producer, read_writer
from assess_successor_stock_holdout import read
from replay_qkvz_family import differing, sha
from screen_gdn30_convolution import convolution_weight


def convolution_reference(history, inputs, weight, *, round_products):
    windows = torch.cat((history.T, inputs)).unfold(0, 4, 1)
    if round_products:
        p = (windows.float() * weight.float()).to(torch.bfloat16).float()
        reduced = ((p[..., 0] + p[..., 1]) + p[..., 2]) + p[..., 3]
        return (reduced / (1 + torch.exp2(-reduced * 1.4426950408889634))).to(torch.bfloat16)
    return torch.nn.functional.silu((windows.double() * weight.double()).sum(dim=-1)).to(torch.bfloat16)


def assess(root, control, checkpoint, earlier, *, plan=None):
    current = assess_producer(root, control)
    baseline = read(earlier)
    observer = root / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    result = {}
    for rank, cases in current["ranks"].items():
        weight = convolution_weight(checkpoint, rank, layer=2)
        frames = []
        for (step, slot, rows), case, old in zip(placements, cases, baseline["ranks"][str(rank)], strict=True):
            expected = ("producer_sites_changed_from_stock", "token45_kv_changed_from_stock",
                        "block4_history_words_different_from_stock", "block4_recurrent_words_different_from_stock",
                        "accepted_wire_exact", "raw_logits_exact")
            if any(case[key] != old[key] for key in expected):
                raise ValueError("producer state observation changed the prior causal result")
            writer_step, writer, sites = read_writer(observer, rank, step, slot)
            name = observer / f"dictionary-token45-native-rank-{rank}-step-{writer_step:03}"
            meta = read(name.with_suffix(".json"))
            frame = torch.load(BytesIO(private_bytes(name.with_suffix(".pt"), 256 * 1024)),
                               weights_only=True, map_location="cpu")
            packet = read(observer / f"packet-rank-{rank}-step-{writer_step:03}.json")
            start = meta["starts"][meta["slot"]]
            offset = meta["accepted"] - 1
            if ((meta["rank"], meta["step"], meta["slot"]) != (rank, writer_step, writer["owner"])
                    or not 0 <= offset < 4 or writer["row"] != start + 1
                    or packet["positions"][start:start + 4] != [44, 45, 46, 47]
                    or meta["starts"] != packet["query_starts"]
                    or {k: sha(v) for k, v in frame.items()} != meta["hashes"]
                    or sha(frame["weight"]) != sha(weight)
                    or sha(frame["input"][1]) != sites["gdn.qkv"]
                    or sha(frame["output"][1]) != sites["gdn.conv"]):
                raise ValueError("token-45 native state or convolution frame lost authenticated provenance")
            history = frame["history"][:, offset:offset + 3]
            if sha(history) != meta["consumed_history_sha256"]:
                raise ValueError("native consumed convolution history differs from its receipt")
            identity = {key: packet[key][meta["slot"]] for key in ("seed_hmac", "input_hmac", "proposal_hmac")}
            frames.append((meta, history, frame["input"], frame["output"], identity))
        solo_meta, solo_history, solo_input, solo_output, solo_identity = frames[0]
        comparisons = []
        for meta, history, inputs, output, identity in frames:
            reference = {}
            for name, products in (("fp64", False), ("rounded_products", True)):
                expected = convolution_reference(history, inputs, weight, round_products=products)
                fixed_history = convolution_reference(solo_history, inputs, weight, round_products=products)
                fixed_input = convolution_reference(history, solo_input, weight, round_products=products)
                first = inputs.clone()
                first[0].copy_(solo_input[0])
                fixed_first = convolution_reference(history, first, weight, round_products=products)
                solo_reference = convolution_reference(solo_history, solo_input, weight, round_products=products)
                reference[name] = dict(
                    native_vs_reference_token45=differing(output[1], expected[1]),
                    native_solo_vs_reference_token45=differing(solo_output[1], solo_reference[1]),
                    reference_vs_solo_token45=differing(expected[1], solo_reference[1]),
                    reference_with_solo_history_vs_solo_token45=differing(fixed_history[1], solo_reference[1]),
                    reference_with_solo_inputs_vs_solo_token45=differing(fixed_input[1], solo_reference[1]),
                    reference_with_solo_token44_vs_solo_token45=differing(fixed_first[1], solo_reference[1]),
                )
            comparisons.append(dict(
                writer_step=meta["step"], slot=meta["slot"], accepted=meta["accepted"],
                native_indices=meta["indices"], accepted_exact=meta["accepted"] == solo_meta["accepted"],
                token44_seed_exact=identity["seed_hmac"] == solo_identity["seed_hmac"],
                proposal_exact=identity["proposal_hmac"] == solo_identity["proposal_hmac"],
                whole_input_span_exact=identity["input_hmac"] == solo_identity["input_hmac"],
                input_words_different=[differing(a, b) for a, b in zip(inputs, solo_input, strict=True)],
                native_output_words_different=[differing(a, b) for a, b in zip(output, solo_output, strict=True)],
                history_words_different=[differing(a.contiguous(), b.contiguous())
                                         for a, b in zip(history.T, solo_history.T, strict=True)],
                recurrent_read_sha256=meta["recurrent_sha256"],
                recurrent_heads_different=[i for i, (a, b) in enumerate(
                    zip(meta["recurrent_heads"], solo_meta["recurrent_heads"], strict=True)) if a != b],
                reference=reference,
            ))
        if plan is not None and rank == 0:
            cells = {}
            for meta, history, inputs, output, identity in frames[1:3]:
                diff = torch.nonzero(inputs[0].view(torch.int16) != solo_input[0].view(torch.int16)).flatten().tolist()
                if (len(diff) != 2 or sha(history) != sha(solo_history) or sha(inputs[1]) != sha(solo_input[1])
                        or sha(output[0]) != sha(solo_output[0]) or identity["seed_hmac"] != solo_identity["seed_hmac"]):
                    raise ValueError("token-44 plan requires the retained two-word antecedent")
                cells[str(meta["slot"])] = dict(
                    accepted=meta["accepted"], history_sha256=sha(history), input_sha256=sha(inputs),
                    output_sha256=sha(output), solo44_output_sha256=sha(solo_output[0]),
                    solo45_output_sha256=sha(solo_output[1]),
                    columns=diff, words=[int(solo_input[0].view(torch.uint16)[i]) for i in diff],
                    solo44_input_sha256=sha(solo_input[0]),
                )
            with open(plan / "token44-convolution.json", "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
                json.dump(dict(weight_sha256=sha(weight), placements=cells), stream, sort_keys=True)
        result[rank] = dict(weight_sha256=sha(weight), comparisons=comparisons)
    return dict(ranks=result, producer=current, restored_stream=current["restored_stream"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "control", "checkpoint", "earlier"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(**vars(args)), indent=2))
