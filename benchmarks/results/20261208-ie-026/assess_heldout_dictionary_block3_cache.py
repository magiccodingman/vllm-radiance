"""Grade QSA V-only substitution and the resolved FP8 attention cache reads."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path

import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_heldout_dictionary_block2_recurrent import assess as assess_recurrent
from assess_heldout_dictionary_gdn_candidate import fingerprint
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_heldout_qsa7 import capture
from assess_successor_stock_holdout import read
from assess_verifier_successor_qsa3_reference import out_weight
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import differing, sha
from replay_qsa3_qkv import checkpoint_qkv


def attention(frame, dtype):
    key = frame["key"].view(dtype).double().transpose(0, 1)
    value = frame["value"].view(dtype).double().transpose(0, 1)
    heads, width = frame["query"].shape
    kv_heads = key.shape[0]
    if heads % kv_heads or not all(bool(torch.isfinite(t).all()) for t in (key, value)):
        raise ValueError("invalid selected FP8 attention head groups or data")
    query = frame["query"].double().reshape(kv_heads, heads // kv_heads, width)
    probability = torch.softmax((query @ key.transpose(-2, -1)) * width**-0.5, dim=-1)
    return (probability @ value).reshape(heads, width).to(torch.bfloat16)


def read_cache(observer, rank, step, slot, rows, *, shadow=False, layer=3):
    name = observer / f"dictionary-qsa{layer}-cache-rank-{rank}-step-{step:03}"
    receipt = read(name.with_suffix(".json"))
    dtype = {"torch.float8_e4m3fn": torch.float8_e4m3fn,
             "torch.float8_e4m3fnuz": torch.float8_e4m3fnuz}[receipt["dtype"]]
    frames = torch.load(BytesIO(private_bytes(name.with_suffix(".pt"), 1024 * 1024)),
                        weights_only=True, map_location="cpu")
    if (receipt["rank"], receipt["step"], receipt["slot"], receipt["rows"], len(frames)) != (rank, step, slot, rows, 4):
        raise ValueError("QSA cache receipt does not match the sealed placement")
    queries = [sha(frame["query"]) for frame in frames]
    outputs = [sha(frame["stock"]) for frame in frames]
    prefix = "qsa" if layer == 3 else f"qsa{layer}"
    stock_site = f"{prefix}.cache-stock-attention" if shadow and rows == 8 else f"{prefix}.attention-result"
    if (queries != fingerprint(observer, rank, step, slot, f"{prefix}.main-query")
            or outputs != fingerprint(observer, rank, step, slot, stock_site)):
        raise ValueError("QSA cache frame changed independent query or output")
    packet = read(observer / f"packet-rank-{rank}-step-{step:03}.json")
    start, stop = packet["query_starts"][slot:slot + 2]
    positions = packet["positions"][start:stop]
    if positions != [46, 47, 48, 49]:
        raise ValueError("QSA cache receipt lost the authenticated verifier positions")
    for offset, (position, row, frame) in enumerate(zip(positions, receipt["selected"], frames, strict=True)):
        selected = row["logical"]
        scheduler_offset = packet["computed_tokens_host"][slot] + offset
        # The first capture stored the scheduler offset in the position field.
        if layer != 3:
            position_valid = row["position"] == position
        elif "scheduler_computed_offset" in row:
            position_valid = row["position"] == position and row["scheduler_computed_offset"] == scheduler_offset
        else:
            position_valid = row["position"] == scheduler_offset
        if (not position_valid or row["owner"] != slot or not 0 < len(selected) <= 64
                or not all(0 <= i <= position for i in selected) or len(set(selected)) != len(selected)
                or len(row["physical_pages"]) != len(selected)
                or any(p < 0 for p in row["physical_pages"])
                or set(frame) != {"query", "stock", "key", "value"}
                or {key: sha(value) for key, value in frame.items()} != row["hashes"]
                or frame["key"].shape != frame["value"].shape
                or frame["key"].shape[0] != len(selected)):
            raise ValueError("QSA cache raw bytes do not match selected-token receipt")
    return receipt, dtype, frames


def assess(root, stock, checkpoint, frontier, split, repaired, recurrent_capture, baseline, verified, *, plan=None, candidate=None, partial_placement=False, output_plan=None, output_trial=None):
    if partial_placement and candidate is None:
        raise ValueError("partial evidence is only supported for a causal cache replay")
    previous = assess_recurrent(root, stock, checkpoint, frontier, split, repaired, candidate=recurrent_capture,
                                verified_frontier=None if partial_placement else verified,
                                allow_relocated=partial_placement)
    old = read(baseline)
    observer = root / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    result = {}
    manifest = {}
    causal = {}
    output_controls = {}
    for rank in (0, 1):
        weight = checkpoint_qkv(checkpoint, rank, layer=3)
        qkv = old["ranks"][str(rank)]["projections"]["qkv"]
        cases = []
        captures = [read_cache(observer, rank, *layout, shadow=candidate is not None) for layout in placements]
        solo_meta, dtype, solo_frames = captures[0]
        for index, ((step, slot, rows), (meta, live_dtype, frames)) in enumerate(zip(placements, captures, strict=True)):
            if live_dtype != dtype:
                raise ValueError("QSA FP8 format changed")
            _, raw = capture(observer, rank, step, slot, rows, sha(weight), family="block3", kind="qkv")
            prior = qkv["comparisons"][index]
            if sha(raw["input"]) != prior["input_sha256"] or sha(raw["stock"]) != prior["stock_sha256"]:
                raise ValueError("QSA V trial changed the frozen stock projection")
            apply = observer / f"dictionary-qsa3-v-apply-step-{step:03}.json"
            effective = fingerprint(observer, rank, step, slot, "qsa.effective-qkv")
            solo_effective = fingerprint(observer, rank, *placements[0][:2], "qsa.effective-qkv")
            if effective != solo_effective:
                raise ValueError("effective QKV differs from solo after V-only substitution")
            if rank == 1 and rows == 8:
                row = read(apply)
                if (row["step"], row["slot"], row["position"], row["exact_sha256"], row["peers_exact"]) != (
                    step, slot, 48, qkv["solo_reference_sha256"], True
                ):
                    raise ValueError("mixed rank-one V substitution lost its receipt")
            elif rank == 1 and apply.exists():
                raise ValueError("V substitution touched a solo control")
            details = []
            for position, (solo_row, row, a, b) in enumerate(
                zip(solo_meta["selected"], meta["selected"], solo_frames, frames, strict=True), 46
            ):
                seq_a, seq_b = solo_row["logical"], row["logical"]
                one, two = {x: i for i, x in enumerate(seq_a)}, {x: i for i, x in enumerate(seq_b)}
                common = sorted(one.keys() & two.keys())
                ref_a, ref_b = attention(a, dtype), attention(b, dtype)
                details.append(dict(
                    position=position, selected_count=len(seq_b), order_exact=seq_a == seq_b,
                    membership_exact=one.keys() == two.keys(), query_exact=sha(a["query"]) == sha(b["query"]),
                    key_tokens_changed=[x for x in common if sha(a["key"][one[x]]) != sha(b["key"][two[x]])],
                    value_tokens_changed=[x for x in common if sha(a["value"][one[x]]) != sha(b["value"][two[x]])],
                    native_output_words_changed=differing(a["stock"], b["stock"]),
                    fp64_bf16_words_changed=differing(ref_a, ref_b),
                    native_vs_fp64_words=differing(b["stock"], ref_b),
                    physical_pages=row["physical_pages"], hashes=row["hashes"],
                ))
            cases.append(dict(step=step, slot=slot, rows=rows, selected=details))
        if candidate is not None:
            cert = read(candidate)["ranks"][str(rank)]
            writers = read(observer / f"dictionary-qsa3-writers-rank-{rank}.json")
            producer = []
            for write in writers:
                packet = read(observer / f"packet-rank-{rank}-step-{write['step']:03}.json")
                for row in write["writers"]:
                    if (write["rank"] != rank or write["rows"] != packet["real_rows"]
                            or packet["positions"][row["row"]] != 45 or row["logical"] != 45):
                        raise ValueError("QSA token-45 writer lost its packet coordinates")
                    producer.append(dict(step=write["step"], record=row, owner=packet["owners"][row["owner"]]))
            causal_cases = []
            first = fingerprint(observer, rank, *placements[0][:2], "qsa.attention-result")
            for layout, case, prior, (meta, _, frames) in zip(placements, cases, cert, captures, strict=True):
                step, slot, rows = layout
                for now, old_row in zip(case["selected"], prior["selected"], strict=True):
                    if any(now[k] != old_row[k] for k in old_row if k != "physical_pages"):
                        raise ValueError("token-45 replay changed observed stock K/V or its native FP64 controls")
                actual = fingerprint(observer, rank, step, slot, "qsa.attention-result")
                path = observer / f"dictionary-qsa3-token45-rank-{rank}-step-{step:03}.json"
                if rows == 8:
                    if read(path) != dict(step=step, rank=rank, slot=slot, token=45, shadow_stock_exact=True,
                                          peers_exact=True, live_cache_written=False, effective=actual):
                        raise ValueError("token-45 replay lost compact native or peer fidelity")
                elif path.exists():
                    raise ValueError("token-45 replay touched the solo control")
                selected = meta["selected"][0]
                index = selected["logical"].index(45)
                owner = read(observer / f"packet-rank-{rank}-step-{step:03}.json")["owners"][slot]
                matches = [record for record in producer if record["owner"] == owner and record["step"] < step
                           and record["record"]["physical_page"] == selected["physical_pages"][index]
                           and record["record"]["key_sha256"] == sha(frames[0]["key"][index])
                           and record["record"]["value_sha256"] == sha(frames[0]["value"][index])]
                causal_cases.append(dict(
                    step=step, slot=slot, rows=rows,
                    attention_positions_changed=[46 + i for i, (a, b) in enumerate(zip(first, actual, strict=True)) if a != b],
                    token45_writer_matches=[item["step"] for item in matches],
                    token45_writer_rows=[item["record"]["row"] for item in matches],
                    frozen_predecessor_state_exact=previous["predecessor"]["ranks"][rank][len(causal_cases)][
                        "frozen_native_state_exact"
                    ],
                ))
            weight = out_weight(checkpoint, rank, layer=3)
            output_frames = [capture(observer, rank, *layout, sha(weight), family="block3", kind="out")[1]
                             for layout in placements]
            solo_out = output_frames[0]
            reference, accounts = certify_tiled_fp64_bf16_projection(solo_out["input"], weight)
            for result_case, frame in zip(causal_cases, output_frames, strict=True):
                matches = [sha(a) == sha(b) for a, b in zip(solo_out["input"], frame["input"], strict=True)]
                result_case["output_input_rows_exact"] = matches
                result_case["output_stock_vs_solo"] = [
                    differing(a, b) for a, b in zip(solo_out["stock"], frame["stock"], strict=True)
                ]
                result_case["output_stock_vs_exact_at_matched_rows"] = [
                    differing(a, b) if same else None
                    for a, b, same in zip(frame["stock"], reference, matches, strict=True)
                ]
                result_case["output_input_sha256"] = sha(frame["input"])
                result_case["output_stock_sha256"] = sha(frame["stock"])
            if output_plan is not None and rank == 1:
                if (sha(reference) != sha(solo_out["stock"]) or any(
                    not all(case["output_input_rows_exact"]) for case in causal_cases
                )):
                    raise ValueError("rank-one output plan requires an exact solo numerical oracle")
                mask = [i for i, count in enumerate(causal_cases[1]["output_stock_vs_solo"]) if count]
                if mask != [0, 1, 2] or sha(output_frames[1]["stock"]) != sha(output_frames[2]["stock"]):
                    raise ValueError("rank-one output plan lost its repeated three-row mask")
                manifest = dict(mask=mask, weight_sha256=sha(weight), input_sha256=sha(solo_out["input"]),
                                stock_sha256=sha(output_frames[1]["stock"]), exact_sha256=sha(reference))
                for name, raw in (
                    ("qsa3-out-reference.json", json.dumps(manifest, sort_keys=True).encode()),
                    ("qsa3-out-rank1.raw", reference.contiguous().view(torch.uint8).numpy().tobytes()),
                ):
                    with open(output_plan / name, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
                        stream.write(raw)
            if output_trial is not None:
                prior = read(output_trial)["cache_intervention"][str(rank)]
                for case, old_case in zip(causal_cases, prior["cases"], strict=True):
                    for key in ("output_input_sha256", "output_stock_sha256", "output_stock_vs_solo"):
                        if case[key] != old_case[key]:
                            raise ValueError("output intervention changed the frozen GEMM operand or stock result")
                if rank == 1 and sha(reference) != sha(solo_out["stock"]):
                    raise ValueError("rank-one output certificate no longer matches stock solo")
                proof = []
                for step, slot, rows in placements:
                    expected = [sha(row) for row in reference] if rank == 1 else fingerprint(
                        observer, rank, step, slot, "qsa.out_local"
                    )
                    actual = fingerprint(observer, rank, step, slot, "qsa.out_replayed")
                    path = observer / f"dictionary-qsa3-out-apply-step-{step:03}.json"
                    if actual != expected:
                        raise ValueError("effective block-three projection differs from its scoped oracle")
                    if rank == 1 and rows == 8:
                        if read(path) != dict(step=step, slot=slot, mask=[0, 1, 2], peers_exact=True,
                                              exact_sha256=sha(reference)):
                            raise ValueError("block-three output intervention lost its three-row receipt")
                    elif rank == 1 and path.exists():
                        raise ValueError("block-three projection intervention altered a solo control")
                    proof.append(dict(step=step, slot=slot, rows=rows,
                                      block_three_exact=fingerprint(observer, rank, step, slot, "exit.03.block")
                                      == fingerprint(observer, rank, *placements[0][:2], "exit.03.block")))
                ordered_sites = (
                    "exit.01.block", "exit.02.block", "layer3.input", "successor.layer3.carried_block",
                    "successor.layer3.carried_injection", "attn_hc3.residual_in", "attn_hc3.block_in",
                    "attn_hc3.residual_out", "attn_hc3.norm", "attn_hc3.down_packed", "attn_hc3.silu",
                    "attn_hc3.up", "layer3.attention_input", "qsa.input", "qsa.raw-qkv",
                )
                observed = read(observer / f"dictionary-qsa3-writer-operands-rank-{rank}.json")
                writers_by_location = {(item["step"], item["record"]["row"]): item["record"] for item in producer}
                solo_steps = causal_cases[0]["token45_writer_matches"]
                if len(solo_steps) != 1:
                    raise ValueError("token-45 producer trace requires one bound solo writer")

                def writer_sites(step, row):
                    record = writers_by_location[step, row]
                    row = str(row)
                    sites = {key: rows[row] for key, rows in observed[str(step)].items() if row in rows}
                    if sites.get("qsa.raw-qkv") != record["qkv_sha256"] or "qsa.input" not in sites:
                        raise ValueError("token-45 upstream trace does not bind to the written QKV")
                    return sites

                solo_sites = writer_sites(solo_steps[0], causal_cases[0]["token45_writer_rows"][0])
                for case, item in zip(causal_cases, proof, strict=True):
                    matches = case["token45_writer_matches"]
                    if len(matches) != 1:
                        raise ValueError("token-45 producer comparison requires one bound writer per arm")
                    writer_row = case["token45_writer_rows"][0]
                    live_sites = writer_sites(matches[0], writer_row)
                    if live_sites.keys() != solo_sites.keys():
                        raise ValueError("token-45 producer trace coverage changed")
                    item.update(writer_step=matches[0], writer_row=writer_row, writer_sites=live_sites,
                                writer_differences=[site for site in ordered_sites
                                                    if live_sites.get(site) != solo_sites.get(site)])
                output_controls[rank] = proof
            causal[rank] = dict(cases=causal_cases, weight_sha256=sha(weight), reference_sha256=sha(reference),
                                certified_solo_words=sum(a["words"] for a in accounts),
                                writers=[dict(step=item["step"], **item["record"]) for item in producer])
        if plan is not None:
            solo_row = solo_meta["selected"][0]
            solo_frame = solo_frames[0]
            index = solo_row["logical"].index(45)
            key, value = solo_frame["key"][index], solo_frame["value"][index]
            if any(case["selected"][0]["key_tokens_changed"] != [45]
                   or case["selected"][0]["value_tokens_changed"] != [45] for case in cases[1:3]):
                raise ValueError("cache replay plan requires the repeated one-token K/V witness")
            manifest[str(rank)] = dict(
                solo=dict(key_sha256=sha(key), value_sha256=sha(value)),
                captures={str(role["control_step"]): meta["selected"]
                          for role, (meta, _, _) in zip(assessed_placements(observer)[1], captures, strict=True)},
            )
            data = key.contiguous().numpy().tobytes() + value.contiguous().numpy().tobytes()
            with open(plan / f"qsa3-token45-rank-{rank}.raw", "xb",
                      opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
                stream.write(data)
        result[rank] = cases
    if plan is not None:
        with open(plan / "qsa3-token45-reference.json", "x",
                  opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
            json.dump(manifest, stream, sort_keys=True)
    report = dict(ranks=result, verifier=previous.get("verifier", previous["predecessor"]["ranks"]),
                  restored_stream=previous["restored_stream"],
                  all_four_predecessor_controls_exact=not partial_placement)
    if candidate is not None:
        report["cache_intervention"] = causal
    if output_trial is not None:
        report["output_intervention"] = output_controls
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "checkpoint", "frontier", "split", "repaired",
                 "recurrent_capture", "baseline", "verified"):
        parser.add_argument(name, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", type=Path)
    modes.add_argument("--candidate", type=Path)
    parser.add_argument("--partial-placement", action="store_true")
    parser.add_argument("--output-plan", type=Path)
    parser.add_argument("--output-trial", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(**vars(args)), indent=2))
