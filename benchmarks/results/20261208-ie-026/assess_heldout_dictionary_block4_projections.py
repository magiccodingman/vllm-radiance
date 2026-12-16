"""Certify block-four GEMMs and compare the token-45 producer's packed operands."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path

import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_heldout_dictionary_block4 import assess as assess_frontier
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_heldout_qsa7 import capture
from assess_successor_stock_holdout import read
from assess_verifier_successor_qsa3_reference import out_weight
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import checkpoint_weight, differing, sha


def count_words(a, b):
    if a.shape != b.shape or a.dtype != b.dtype or a.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("producer projection dtype or geometry changed")
    storage = torch.int32 if a.dtype == torch.float32 else torch.int16
    return int(torch.count_nonzero(a.contiguous().view(storage) != b.contiguous().view(storage)))


def assess(root, stock, checkpoint, frontier, split, repaired, recurrent_capture, baseline, verified,
           candidate, output_trial, predecessor, block4, *, partial_placement=False, plan=None, producer_plan=None):
    current = assess_frontier(root, stock, checkpoint, frontier, split, repaired, recurrent_capture, baseline,
                              verified, candidate, output_trial, predecessor, partial_placement=partial_placement)
    prior = read(block4)
    observer = root / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    result = {}
    manifest = {}
    for rank, cases in current["ranks"].items():
        for case, old in zip(cases, prior["ranks"][str(rank)], strict=True):
            if (any(case["sites"].get(site) != digest for site, digest in old["sites"].items())
                    or any(case["writer_sites"].get(site) != digest for site, digest in old["writer_sites"].items())):
                raise ValueError("block-four projection capture changed frozen boundary or producer fingerprints")
        writer_ledger = {item["step"]: item["writers"] for item in read(
            observer / f"dictionary-qsa3-writers-rank-{rank}.json"
        )}
        producer = []
        for case in cases:
            step = case["writer_step"]
            writer, = [w for w in writer_ledger[step] if w["row"] == case["writer_row"]]
            if writer["qkv_sha256"] != case["writer_sites"]["qsa.raw-qkv"]:
                raise ValueError("token-45 raw producer row is not the matched writer")
            raw = private_bytes(observer / f"dictionary-token45-projections-rank-{rank}-step-{step:03}.pt",
                                512 * 1024)
            bundle = torch.load(BytesIO(raw), weights_only=True, map_location="cpu")
            data = {site: by_row[writer["row"]] for site, by_row in bundle.items() if writer["row"] in by_row}
            if not {"gdn0.producer_qkvz_input", "gdn0.qkvz_raw", "gdn0.ba_raw",
                    "gdn.producer_qkvz_input", "gdn.qkvz_stock", "gdn.ba_raw"} <= data.keys():
                raise ValueError("token-45 raw producer projection trace is incomplete")
            if any(sha(value) != case["writer_sites"].get(site) for site, value in data.items()):
                raise ValueError("token-45 raw projection differs from authenticated writer boundary")
            producer.append((step, data))
        solo = producer[0][1]
        producer_weight = checkpoint_weight(checkpoint, rank, layer=2)
        producer_exact, _ = certify_tiled_fp64_bf16_projection(
            solo["gdn.producer_qkvz_input"].unsqueeze(0), producer_weight
        )
        if producer_plan is not None and rank == 1:
            path = producer_plan / "gdn2-token45-reference.json"
            variants = []
            for case, (step, frame) in zip(cases[1:3], producer[1:3], strict=True):
                packet = read(observer / f"packet-rank-{rank}-step-{step:03}.json")
                stock = frame["gdn.qkvz_stock"]
                exact = producer_exact[0]
                changed = torch.nonzero(stock.view(torch.int16) != exact.view(torch.int16)).flatten().tolist()
                if (len(changed) != 1 or changed[0] >= 4096
                        or sha(frame["gdn.producer_qkvz_input"]) != sha(solo["gdn.producer_qkvz_input"])):
                    raise ValueError("token-45 producer plan requires one changed QKV word on identical input")
                row = case["writer_row"]
                slot = next(i for i, (a, b) in enumerate(zip(packet["query_starts"], packet["query_starts"][1:]))
                            if a <= row < b)
                variant = {key: packet[key] for key in ("graph_mode", "query_starts", "positions", "real_rows",
                                                        "input_hmac", "proposal_hmac", "seed_hmac")}
                variant.update(slot=slot, row=row, index=changed[0], stock_sha256=sha(stock),
                               exact_sha256=sha(exact), word=int(exact.view(torch.uint16)[changed[0]]))
                variants.append(variant)
            manifest = dict(variants=variants, weight_sha256=sha(producer_weight),
                            input_sha256=sha(solo["gdn.producer_qkvz_input"]))
            with open(path, "x", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
                json.dump(manifest, stream, sort_keys=True)
        operand_results = []
        for step, frame in producer:
            changed = {}
            for layer, prefix, stock_site in ((0, "gdn0", "gdn0.qkvz_raw"), (2, "gdn", "gdn.qkvz_stock")):
                operand_site = f"{prefix}.producer_qkvz_input"
                changed[layer] = dict(
                    input_words_different=count_words(solo[operand_site], frame[operand_site]),
                    qkvz_words_different=count_words(solo[stock_site], frame[stock_site]),
                    ba_words_different=count_words(solo[f"{prefix}.ba_raw"], frame[f"{prefix}.ba_raw"]),
                )
            changed[2]["qkvz_vs_checkpoint_reference"] = (
                count_words(producer_exact[0], frame["gdn.qkvz_stock"])
                if changed[2]["input_words_different"] == 0 else None
            )
            operand_results.append(dict(writer_step=step, comparison=changed))
        projections = {}
        for kind, weight in (("qkvz", checkpoint_weight(checkpoint, rank, layer=4)),
                             ("out", out_weight(checkpoint, rank, layer=4, projection="linear_attn.out_proj"))):
            frames = [capture(observer, rank, *layout, sha(weight), family="block4", kind=kind)[1]
                      for layout in placements]
            stock_solo = frames[0]
            exact, accounts = certify_tiled_fp64_bf16_projection(stock_solo["input"], weight)
            comparisons = []
            for (step, slot, rows), frame in zip(placements, frames, strict=True):
                matched = [sha(a) == sha(b) for a, b in zip(stock_solo["input"], frame["input"], strict=True)]
                comparison = dict(
                    step=step, slot=slot, rows=rows, input_sha256=sha(frame["input"]), stock_sha256=sha(frame["stock"]),
                    inputs_exact_vs_solo=matched,
                    stock_vs_solo=[differing(a, b) for a, b in zip(stock_solo["stock"], frame["stock"], strict=True)],
                    stock_vs_exact_at_matched_rows=[differing(a, b) if same else None
                                                   for a, b, same in zip(frame["stock"], exact, matched, strict=True)],
                )
                if kind == "qkvz":
                    sections = (("qkv", slice(4096)), ("z", slice(4096, 6144)))
                    comparison["stock_vs_solo_by_section"] = {
                        name: [differing(a, b) for a, b in zip(
                            stock_solo["stock"][:, region], frame["stock"][:, region], strict=True
                        )] for name, region in sections
                    }
                    comparison["stock_vs_exact_by_section"] = {
                        name: [differing(a, b) if same else None for a, b, same in zip(
                            frame["stock"][:, region], exact[:, region], matched, strict=True
                        )] for name, region in sections
                    }
                comparisons.append(comparison)
            if plan is not None and kind == "qkvz":
                if not all(all(case["inputs_exact_vs_solo"]) for case in comparisons):
                    raise ValueError("block-four QKV plan requires identical focal projection inputs")
                qkv = exact[:, :4096].contiguous()
                manifest[str(rank)] = dict(weight_sha256=sha(weight), input_sha256=sha(stock_solo["input"]),
                                           qkv_sha256=sha(qkv),
                                           stock_by_step={str(role["control_step"]): sha(frame["stock"])
                                                          for role, frame in zip(assessed_placements(observer)[1],
                                                                                 frames, strict=True)})
                with open(plan / f"gdn4-qkv-rank-{rank}.raw", "xb",
                          opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
                    stream.write(qkv.view(torch.uint8).numpy().tobytes())
            projections[kind] = dict(weight_sha256=sha(weight), reference_sha256=sha(exact),
                                     certified_solo_words=sum(item["words"] for item in accounts), cases=comparisons)
        result[rank] = dict(producer_operands=operand_results, projections=projections,
                            producer_layer2_checkpoint_sha256=sha(producer_weight))
    if plan is not None:
        with open(plan / "gdn4-qkv-reference.json", "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
            json.dump(manifest, stream, sort_keys=True)
    return dict(ranks=result, verifier=current["verifier"], restored_stream=current["restored_stream"],
                all_four_predecessor_controls_exact=current["all_four_predecessor_controls_exact"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "checkpoint", "frontier", "split", "repaired", "recurrent_capture",
                 "baseline", "verified", "candidate", "output_trial", "predecessor", "block4"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--partial-placement", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--producer-plan", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(**vars(args)), indent=2))
