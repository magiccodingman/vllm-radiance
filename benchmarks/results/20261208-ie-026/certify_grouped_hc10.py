"""Authenticate live Block 10 MLP HyperConnection projection operands."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path

from safetensors import safe_open
import torch

from assess_first_decode_boundaries import read
from assess_grouped_hc_down_exact import private_bytes
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qwen4_hc_projection import digest, load_weight
from replay_qsa3_qkv import differing


def checkpoint_up(model):
    name = "model.language_model.layers.10.mlp_hyper_connection.input_mix_weight_up.weight"
    index = read(model / "model.safetensors.index.json")["weight_map"]
    with safe_open(model / index[name], framework="pt", device="cpu") as source:
        return source.get_tensor(name)


def certify(run, trace, model, down_payload=None):
    root = run / "observer/forced-mode"
    if trace["run"] != run.name or not trace["stock_bracket_exact"]:
        raise ValueError("The HC capture does not match the frozen live trace")
    if any(route != "decomposed" for arm in trace["hc10_routes"].values() for route in arm.values()):
        return dict(run=run.name, routes=trace["hc10_routes"], packed_projections_screened=False)

    result = {}
    for kind, weight, input_site, output_site in (
        ("down", load_weight(model, layer=10)[0], "norm", "down_packed"),
        ("up", checkpoint_up(model), "silu", "up"),
    ):
        weight_hash = digest(weight)
        ranks = {}
        for rank in (0, 1):
            frames = {}
            for placement, prefix in (("solo", "solo-"), ("grouped", "")):
                filename = root / f"{prefix}first-decode-hc10-rank-{rank}.pt"
                bundle = torch.load(BytesIO(private_bytes(filename, 128 * 1024)), weights_only=True)
                row = bundle[kind]
                sites = trace["hc10_boundaries"][placement][str(rank)]
                if (bundle["route"] != "decomposed" or row["weight_sha256"] != weight_hash
                        or row["input"].shape != (weight.shape[1],) or row["output"].shape != (weight.shape[0],)
                        or any(t.dtype != torch.bfloat16 for t in (weight, row["input"], row["output"]))
                        or digest(row["input"]) != sites[f"layer10.hc_mix.{input_site}"]["sha256"]
                        or digest(row["output"]) != sites[f"layer10.hc_mix.{output_site}"]["sha256"]):
                    raise ValueError(f"HC10 {kind} rank {rank} {placement} lost operand or checkpoint identity")
                frames[placement] = row

            a, b = frames.values()
            same_input = not differing(a["input"], b["input"])
            receipt = dict(same_input=same_input, stock_different_words=differing(a["output"], b["output"]))
            if same_input:
                canonical, proof = certify_tiled_fp64_bf16_projection(a["input"].unsqueeze(0), weight)
                certified = sum(t["fp64_interval_certified"] + t["exact_rational_checks"] for t in proof)
                if certified != weight.shape[0]:
                    raise ValueError("HC10 reference is incomplete")
                reference = canonical[0]
                receipt.update(
                    input_sha256=digest(a["input"]), reference_sha256=digest(reference),
                    certified_words=certified,
                    stock_vs_reference={p: differing(row["output"], reference) for p, row in frames.items()},
                    stock_sha256={p: digest(row["output"]) for p, row in frames.items()},
                    stock_vs_reference_indices={
                        p: (row["output"].view(torch.int16) != reference.view(torch.int16)).nonzero().flatten().tolist()
                        for p, row in frames.items()
                    },
                )
                if kind == "down" and rank == 0 and down_payload is not None:
                    fd = os.open(down_payload, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(reference.contiguous().view(torch.uint8).numpy().tobytes())
            ranks[str(rank)] = receipt
        result[kind] = dict(weight_sha256=weight_hash, ranks=ranks)
    return dict(run=run.name, routes=trace["hc10_routes"], packed_projections_screened=True,
                projections=result, restored_stream=trace["restored_stream"])


def certify_block0_window(run, trace, model, payload_dir=None, *, branch="attn"):
    """Classify packed-down and up arithmetic on matched native position pairs."""
    from qwen_r9700_lab.dense_bf16_certificate import certified_tiles

    if trace["run"] != run.name or not trace["stock_bracket_exact"] or not trace["restored_stream"]["done"]:
        raise ValueError("Block 0 operand capture is not the verified live run")
    if branch not in ("attn", "mlp"):
        raise ValueError("Unknown Block 0 HyperConnection branch")
    root = run / "observer/forced-mode"
    packed, _ = load_weight(model, layer=0, branch=branch)
    index = read(model / "model.safetensors.index.json")["weight_map"]
    key = f"model.language_model.layers.0.{branch}_hyper_connection.input_mix_weight_up.weight"
    with safe_open(model / index[key], framework="pt", device="cpu") as source:
        weight_up = source.get_tensor(key)
    if packed.shape != (272, 8192) or weight_up.shape != (8192, 256):
        raise ValueError("Unexpected Block 0 HyperConnection projection geometry")
    weights = {"down": packed, "up": weight_up}
    weight_hashes = {kind: digest(weight) for kind, weight in weights.items()}
    positions = {}
    for pos in (52, 53, 54):
        ranks = {}
        for rank in ("0", "1"):
            frames = {}
            for arm, prefix in (("solo", "solo-"), ("grouped", "")):
                filename = root / f"{prefix}first-decode-panel-hc0-operands-position-{pos}-rank-{rank}.pt"
                frames[arm] = torch.load(BytesIO(private_bytes(filename, 96 * 1024)), weights_only=True)
            ranks[rank] = {}
            for kind, weight in weights.items():
                inputs, outputs, exact = {}, {}, {}
                site_in, site_out = ("hc_norm", "hc_packed") if kind == "down" else ("hc_silu", "hc_up")
                for arm, bundle in frames.items():
                    if branch == "attn":
                        frame = bundle[kind]
                        fingerprints = trace["hc0_operand_fingerprints"][str(pos)][arm][rank]
                        input_tap, output_tap = (f"successor.layer0.{site}" for site in (site_in, site_out))
                    else:
                        frame = bundle[f"mlp-{kind}"]
                        prefix = "" if arm == "grouped" else "solo-"
                        decoder = read(root / f"{prefix}first-decode-panel-decoder-position-{pos}-rank-{rank}.json")
                        if (decoder["position"], decoder["rank"], decoder["native_rows"], decoder["index"]) != (
                            pos, int(rank), 8 if arm == "grouped" else 4, (pos - 49) % 4,
                        ):
                            raise ValueError("Block 0 MLP operand capture lost the native focal row")
                        fingerprints = decoder["boundaries"]
                        taps = ("norm", "packed") if kind == "down" else ("silu", "up")
                        input_tap, output_tap = (f"successor.layer0.mlp.{site}" for site in taps)
                    inputs[arm], outputs[arm] = frame["input"], frame["output"]
                    if (frame["weight_sha256"] != weight_hashes[kind]
                            or inputs[arm].shape != (weight.shape[1],)
                            or outputs[arm].shape != (weight.shape[0],)
                            or any(t.dtype != torch.bfloat16 for t in (weight, inputs[arm], outputs[arm]))
                            or digest(inputs[arm]) != fingerprints[input_tap]["sha256"]
                            or digest(outputs[arm]) != fingerprints[output_tap]["sha256"]):
                        raise ValueError("Block 0 retained operand lost checkpoint or live identity")
                    if arm == "grouped" and not differing(inputs["solo"], inputs[arm]):
                        exact[arm] = exact["solo"]
                    else:
                        lhs = inputs[arm].contiguous().view(torch.uint16).numpy().reshape(1, -1)
                        rhs = weight.contiguous().view(torch.uint16).numpy()
                        _, words, _ = next(certified_tiles(lhs, rhs))
                        exact[arm] = torch.from_numpy(words[0]).view(torch.bfloat16)

                def indices(a, b):
                    return (a.view(torch.int16) != b.view(torch.int16)).nonzero().flatten().tolist()

                ranks[rank][kind] = dict(
                    same_input=not differing(inputs["solo"], inputs["grouped"]),
                    certified_words_per_arm=weight.shape[0],
                    input_sha256={arm: digest(value) for arm, value in inputs.items()},
                    stock_sha256={arm: digest(value) for arm, value in outputs.items()},
                    reference_sha256={arm: digest(value) for arm, value in exact.items()},
                    stock_placement_indices=indices(outputs["solo"], outputs["grouped"]),
                    reference_placement_indices=indices(exact["solo"], exact["grouped"]),
                    stock_vs_reference_indices={arm: indices(outputs[arm], exact[arm]) for arm in outputs},
                )
                if payload_dir is not None and pos == 53 and kind == "down" and branch == "attn":
                    for label, tensor in (("stock-solo", outputs["solo"]), ("exact", exact["solo"])):
                        target = payload_dir / f"hc0-down-{label}-position-{pos}-rank-{rank}.bf16"
                        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                        with os.fdopen(fd, "wb") as stream:
                            stream.write(tensor.contiguous().view(torch.uint8).numpy().tobytes())
        positions[pos] = ranks
    return dict(run=run.name, weight_sha256=weight_hashes, positions=positions,
                restored_stream=trace["restored_stream"])


def certify_grouped_packed_hc(run, trace, model, payload_dir=None, *, layer=35):
    branch, gate, position = {
        19: ("attn", "hc19_packed_frozen", 52),
        21: ("mlp", "block21_successor_frozen", 51),
        35: ("mlp", "hc35_packed_frozen", 50),
        39: ("attn", "attn_hc39_frozen", 50),
    }[layer]
    site = {19: "attn_hc19.", 21: "layer21.hc_"}.get(layer, f"layer{layer}.{branch}_hc_")
    index = position - 49
    if (trace["run"] != run.name or not trace[gate] or not trace["restored_stream"]["done"]
            or not trace["stock_bracket_exact"] or trace["peer_full_logit_rows_exact"] != 16):
        raise ValueError(f"Block {layer} checkpoint replay requires a graded native capture")
    root = run / "observer/forced-mode"
    weight, _ = load_weight(model, layer=layer, branch=branch)
    weight_hash = digest(weight)
    ranks = {}
    for rank in (0, 1):
        frames = {}
        for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
            path = root / f"{prefix}first-decode-panel-hc{layer}-packed-position-{position}-rank-{rank}.pt"
            frame = torch.load(BytesIO(private_bytes(path, 32 * 1024)), weights_only=True)
            receipt = read(root / f"{prefix}first-decode-panel-decoder-position-{position}-rank-{rank}.json")
            if ((frame["position"], frame["rank"], frame["rows"], frame["index"]) != (position, rank, rows, index)
                    or (receipt["position"], receipt["rank"], receipt["native_rows"], receipt["index"])
                    != (position, rank, rows, index)
                    or frame["weight_sha256"] != weight_hash
                    or any(frame[key].shape != (size,) or frame[key].dtype != torch.bfloat16
                           or digest(frame[key]) != receipt["boundaries"][site]["sha256"]
                           for key, size, site in (
                               ("input", 8192, site + "norm"),
                               ("output", 272, site + "down_packed"),
                           ))):
                raise ValueError(f"Block {layer} packed {arm} rank {rank} lost native operand identity")
            frames[arm] = frame
        input_exact = not differing(frames["solo"]["input"], frames["grouped"]["input"])
        refs = {}
        for arm, frame in frames.items():
            if arm == "grouped" and input_exact:
                refs[arm] = refs["solo"]
                continue
            expected, proof = certify_tiled_fp64_bf16_projection(frame["input"].unsqueeze(0), weight)
            certified = sum(tile["fp64_interval_certified"] + tile["exact_rational_checks"] for tile in proof)
            if certified != 272:
                raise ValueError(f"Block {layer} packed reference is incomplete")
            refs[arm] = expected[0].contiguous()
        stock = {arm: row["output"] for arm, row in frames.items()}

        def indices(left, right):
            return (left.view(torch.int16) != right.view(torch.int16)).nonzero().flatten().tolist()

        name = f"hc{layer}-packed-position-{position}-rank-{rank}.bf16"
        cell = dict(
            input_exact=input_exact, weight_sha256=weight_hash, certified_words_per_arm=272,
            stock_placement_indices=indices(stock["solo"], stock["grouped"]),
            stock_vs_reference_indices={arm: indices(value, refs[arm]) for arm, value in stock.items()},
            reference_placement_indices=indices(refs["solo"], refs["grouped"]),
        )
        if input_exact:
            reference = refs["solo"]
            cell["payload"] = dict(name=name, input_sha256=digest(frames["solo"]["input"]),
                                   reference_sha256=digest(reference),
                                   stock_sha256={arm: digest(value) for arm, value in stock.items()})
        if payload_dir is not None and input_exact and cell["stock_placement_indices"]:
            fd = os.open(payload_dir / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(reference.view(torch.uint8).numpy().tobytes())
        ranks[str(rank)] = cell
    return dict(run=run.name, position=position, ranks=ranks)


def certify_hc19_position52(run, original, block10_before, mlp14_passive, predecessor, checkpoint, payload_dir=None):
    from assess_grouped_first_qkv_intervention import assess_mlp14_causal

    trace = assess_mlp14_causal(run, original, block10_before, mlp14_passive)
    root = run / "observer/forced-mode"
    prior = predecessor / "observer/forced-mode"
    for name in ("solo-trace-score.json", "peer-bracket.json"):
        if read(root / name) != read(prior / name):
            raise ValueError("Block 19 observation changed the graded raw-logit window")
    if {rank: sites[:1] for rank, sites in trace["position52_decoder_differences"].items()} != {
            0: ["exit.19"], 1: ["exit.19"]}:
        raise ValueError("Block 19 observation changed the graded decoder frontier")
    ordered = ("layer19.input", "layer19.carried_block", "layer19.carried_injection",
               "layer19.after_ple", "attn_hc19.residual_out", "attn_hc19.norm",
               "attn_hc19.down_packed", "attn_hc19.injection_out", "attn_hc19.down", "attn_hc19.down_replayed",
               "attn_hc19.silu", "attn_hc19.up", "attn_hc19.effective_up", "attn_hc19.mixed")
    differences = {}
    for rank in (0, 1):
        solo, grouped = [
            read(root / f"{prefix}first-decode-panel-decoder-position-52-rank-{rank}.json")["boundaries"]
            for prefix in ("solo-", "")
        ]
        differences[rank] = [site for site in ordered if solo[site] != grouped[site]]
    trace["hc19_packed_frozen"] = True
    reference = certify_grouped_packed_hc(run, trace, checkpoint, payload_dir, layer=19)
    return dict(reference, differences=differences, restored_stream=trace["restored_stream"],
                peer_full_logit_rows_exact=16, stock_bracket_exact=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "trace", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--down-payload", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--block0-window", action="store_true")
    for layer in (21, 35, 39):
        mode.add_argument(f"--block{layer}-packed", dest="packed_layer", action="store_const", const=layer)
    parser.add_argument("--block35-payload-dir", type=Path)
    parser.add_argument("--block0-payload-dir", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    trace = read(args.trace)
    if args.packed_layer:
        result = certify_grouped_packed_hc(args.run, trace, args.checkpoint, args.block35_payload_dir,
                                          layer=args.packed_layer)
    else:
        result = (certify_block0_window(args.run, trace, args.checkpoint, args.block0_payload_dir) if args.block0_window else
              certify(args.run, trace, args.checkpoint, args.down_payload))
    print(json.dumps(result, indent=2))
