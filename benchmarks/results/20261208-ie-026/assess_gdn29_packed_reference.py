"""Check actual M4/M8 packed operands against checkpoint-bound CPU BF16 rounding."""

import argparse
import json
from pathlib import Path

import torch

from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import checkpoint_weight, differing, sha


PLACEMENTS = ((4, 0), (8, 0), (8, 4))
PARTS = {"qkv": slice(0, 4096), "z": slice(4096, 6144)}
CHECKPOINT53_LAYERS = (2, 5, 6, 8, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26)
PROJECTION_ONLY_FIXTURE_LAYERS = CHECKPOINT53_LAYERS[1:]



def load_frame(observer, rank, rows, start, weight, layer=29):
    name = f"gdn{layer}-qkvz-rank-{rank}-m{rows}-start{start}"
    meta = json.loads((observer / f"{name}.json").read_text())
    if ((meta["rank"], meta["rows"], meta["focal_start"]) != (rank, rows, start)
            or sha(weight) != meta["weight_sha256"]
            or list(weight.shape) != meta["weight_shape"]):
        raise ValueError(f"unverified rank-local QKVZ weight or placement: {name}")
    path = observer / f"{name}.pt"
    if layer in CHECKPOINT53_LAYERS and (path.is_symlink() or path.stat().st_mode & 0o077
                       or path.stat().st_size > 256 * 1024):
        raise ValueError(f"invalid private packed verifier frame: {name}")
    frame = torch.load(path, map_location="cpu", weights_only=True)
    focal_only = layer == 30
    if meta.get("focal_only", False) is not focal_only:
        raise ValueError(f"unexpected packed capture format: {name}")
    for key, width in (("input", 2048), ("stock", 6144)):
        tensor = frame[key]
        if (tensor.dtype != torch.bfloat16 or tensor.shape != (4 if focal_only else rows, width)
                or sha(tensor) != meta[f"{key}_sha256"]):
            raise ValueError(f"invalid sealed {key}: {name}")
    packet_name = f"rank-{rank}-step-{meta['step']:03d}.json"
    packet = json.loads((observer / f"packet-{packet_name}").read_text())
    trace = json.loads((observer / f"target-layer-{packet_name}").read_text())
    slot = trace["slot"]
    if (packet["rank"] != rank or packet["real_rows"] != rows
            or packet["computed_tokens_host"][slot] != (53 if layer in CHECKPOINT53_LAYERS else 49)
            or packet["query_starts"][slot:slot + 2] != [start, start + 4]
            or trace["owner"] != packet["owners"][slot]):
        raise ValueError(f"raw capture is outside its acknowledged focal packet: {name}")
    focal_slice = slice(None) if focal_only else slice(start, start + 4)
    focal_input, focal_output = [frame[key][focal_slice] for key in ("input", "stock")]
    fingerprints = {f"layer{layer}.attention_input": [sha(row) for row in focal_input]}
    prefix = "gdn" if layer == 2 else f"gdn{layer}"
    fingerprints.update({f"{prefix}.{part}": [sha(row) for row in focal_output[:, section]]
                         for part, section in PARTS.items()})
    if any(trace["sites"][site] != hashes for site, hashes in fingerprints.items()):
        raise ValueError(f"raw operands disagree with existing frame fingerprints: {name}")
    return meta, focal_input, focal_output


def error_envelope(stock, reference):
    if not bool(torch.isfinite(stock).all() and torch.isfinite(reference).all()):
        raise ValueError("nonfinite packed projection word")
    gap = (stock.double() - reference.double()).abs()
    def ordered(values):
        words = values.view(torch.int16).int() & 0xFFFF
        return torch.where(words >= 0x8000, 0x8000 - words, words)

    return {
        "max_abs_error": float(gap.max()),
        "max_bf16_word_distance": int((ordered(stock) - ordered(reference)).abs().max()),
    }


def compare(observer, checkpoint, rank, layer=29, *, fixture=None):
    weight = checkpoint_weight(checkpoint, rank, layer)
    frames = [load_frame(observer, rank, rows, start, weight, layer) for rows, start in PLACEMENTS]
    input_differences = [differing(frames[0][1], operand) for _, operand, _ in frames]
    if any(input_differences) and (layer not in (6, 8, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26) or fixture is not None):
        raise ValueError("packed projection focal inputs differ across placements")
    reference, accounts = certify_tiled_fp64_bf16_projection(frames[0][1], weight)
    history = compare_history(observer, rank, layer) if layer in (2, 5, 6, 8, 10, 12, 13, 14, 18, 20, 24, 25, 26) else None
    references = [reference if not changed else certify_tiled_fp64_bf16_projection(operand, weight)[0]
                  for (_, operand, _), changed in zip(frames, input_differences, strict=True)]
    if fixture is not None:
        if layer == 2 and (history is None or len(history) != 4):
            raise ValueError("fixture requires all four matched histories per rank")
        solo_history = None
        for (rows, start), (meta, operand, stock) in zip(PLACEMENTS, frames, strict=True):
            if layer in PROJECTION_ONLY_FIXTURE_LAYERS:
                replacement = reference
                if layer == 10 and rank == 0:
                    if differing(stock, frames[0][2]):
                        raise ValueError("layer-10 rank-0 stock control must be invariant")
                    replacement = stock
                fixture[(rank, rows, start)] = (operand.clone(), stock.clone(), replacement.clone())
                continue
            suffix = f"rank-{rank}-step-{meta['step']:03}.json"
            packet = json.loads((observer / f"packet-{suffix}").read_text())
            trace = json.loads((observer / f"target-layer-{suffix}").read_text())
            slot = trace["slot"]
            full = torch.load(observer / f"gdn{layer}-history-{suffix.removesuffix('.json')}.pt",
                              map_location="cpu", weights_only=True)
            if rows == 4:
                solo_history = full[:, 2:5].contiguous()
            fixture[(rank, rows, start)] = (
                packet["input_hmac"][slot], stock[:, :4096].contiguous(), full,
                reference[:, :4096].contiguous(), solo_history, trace["sites"]["gdn.conv"],
            )
    return {
        "rank": rank,
        **({"history": history} if history is not None else {}),
        "weight_sha256": sha(weight),
        "reference_sha256": sha(reference),
        "certified_words": sum(a["words"] for a in accounts),
        "exact_rational_checks": sum(a["exact_rational_checks"] for a in accounts),
        "placements": [
            {**meta, "reference_error_envelope": error_envelope(stock, local_reference),
             **({"input_words_different_from_solo": changed,
                 "reference_words_different_from_solo": differing(reference, local_reference)}
                if layer in (6, 8, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26) else {}),
             "differences_vs_reference": {
                part: [differing(a, b) for a, b in zip(
                    stock[:, section], local_reference[:, section], strict=True
                )] for part, section in PARTS.items()
            }, "cross_shape_error_envelope": error_envelope(stock, frames[0][2]),
             "differences_vs_solo": {
                part: [differing(a, b) for a, b in zip(
                    stock[:, section], frames[0][2][:, section], strict=True
                )] for part, section in PARTS.items()
            }} for (meta, _, stock), local_reference, changed in zip(frames, references, input_differences, strict=True)
        ],
    }


def compare_history(observer, rank, layer):
    snapshot = {}
    for path in sorted(observer.glob(f"gdn{layer}-history-rank-{rank}-step-*.pt")):
        if path.is_symlink() or path.stat().st_mode & 0o077 or path.stat().st_size > 64 * 1024:
            raise ValueError(f"invalid private GDN history: {path.name}")
        suffix = path.stem.removeprefix(f"gdn{layer}-history-")
        state = json.loads((observer / f"gdn-{suffix}.json").read_text())
        packet = json.loads((observer / f"packet-{suffix}.json").read_text())
        slot, = state["owner_slots"]
        receipt, = state["states"]
        begin, end = receipt["history_window"]
        full = torch.load(path, map_location="cpu", weights_only=True)
        history = full[:, begin:end]
        if (state["rank"] != rank or state["layer"] != layer or state["focal_computed"] != 53
                or packet["computed_tokens_host"][slot] != 53
                or packet["query_starts"] != state["query_starts"]
                or full.shape != (4096, 6) or full.dtype != torch.bfloat16
                or end - begin != 3 or begin != receipt["accepted_tokens"] - 1
                or not 0 <= begin < end <= full.shape[1] or sha(history) != receipt["convolution_sha256"]):
            raise ValueError(f"invalid verifier state receipt: {path.name}")
        snapshot[state["step"]] = (state["owners"], slot, begin, history, full)
    if sorted((owners, slot) for owners, slot, *_ in snapshot.values()) != [(1, 0), (1, 0), (2, 0), (2, 1)]:
        raise ValueError(f"incomplete layer-{layer} verifier history placements")
    return [
        {"mixed_step": m_step, "solo_step": s_step, "focal_slot": slot, "history_start": offset,
         "history_delta_words": [differing(x.contiguous(), y.contiguous())
                                 for x, y in zip(mixed.T, solo.T, strict=True)],
         "full_slot_delta_words": differing(full, base)}
        for m_step, (owners, slot, offset, mixed, full) in snapshot.items() if owners == 2
        for s_step, (solo_owners, _, solo_offset, solo, base) in snapshot.items()
        if solo_owners == 1 and offset == solo_offset
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observer", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--layer", type=int, choices=(*CHECKPOINT53_LAYERS, 29, 30), default=29)
    parser.add_argument("--write-verifier-fixture", type=Path)
    args = parser.parse_args()
    if args.write_verifier_fixture and args.layer not in CHECKPOINT53_LAYERS:
        parser.error("the verifier fixture requires a supported checkpoint-53 layer")
    torch.set_num_threads(2)
    fixture = {} if args.write_verifier_fixture else None
    result = {rank: compare(args.observer, args.checkpoint, rank, args.layer, fixture=fixture)
              for rank in (0, 1)}
    if fixture is not None:
        import os

        fd = os.open(args.write_verifier_fixture, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            torch.save(fixture, stream)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
