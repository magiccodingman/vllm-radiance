"""Certify the captured rank-local vocabulary projection on CPU."""

import argparse
import hashlib
import json
import os
from io import BytesIO
from pathlib import Path

import torch
from safetensors import safe_open

from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection
from assess_grouped_hc_down_exact import private_bytes
from replay_qkvz_family import differing, sha


def evaluate(archive, checkpoint):
    name = "lm_head.weight"
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    output = []
    with safe_open(checkpoint / index["weight_map"][name], framework="pt", device="cpu") as source:
        weight = source.get_slice(name)
        if weight.get_shape() != [248320, 2048]:
            raise ValueError("unexpected rank-local vocabulary layout")
        for rank in (0, 1):
            descriptor = json.loads((archive / f"lm-head-weight-rank-{rank}.json").read_text())
            frames = []
            for path in sorted(archive.glob(f"lm-head-rank-{rank}-step-*.pt")):
                if path.stat().st_size > 2 * 1024**2:
                    raise ValueError("head frame exceeds its bounded capture")
                frame = torch.load(path, weights_only=True, map_location="cpu")
                step = int(path.stem.rsplit("-", 1)[1])
                layer = json.loads((archive / f"target-layer-rank-{rank}-step-{step:03}.json").read_text())
                verifier = json.loads((archive / f"target-verifier-rank-{rank}-step-{step:03}.json").read_text())
                packet = json.loads((archive / f"packet-rank-{rank}-step-{step:03}.json").read_text())
                slot = layer["slot"]
                start, stop = packet["query_starts"][slot:slot + 2]
                if (layer["owner"] != verifier["owner"] or layer["owner"] != packet["owners"][slot]
                        or packet["positions"][start:stop] != [49, 50, 51, 52]
                        or sha(frame["hidden"]) != verifier["hashes"]["hidden"]
                        or not all([sha(row) for row in frame[kind]] == layer["sites"][f"lm-head.{kind}"]
                                   for kind in ("hidden", "local"))):
                    raise ValueError("captured tensors differ from the authenticated witness")
                if (frame["hidden"].shape != (4, 2048) or frame["local"].shape != (4, 124160)
                        or any(t.dtype != torch.bfloat16 for t in frame.values())):
                    raise ValueError("unexpected head evidence shape or precision")
                frames.append((step, packet["real_rows"], start, frame))
            if sorted((rows, start) for _, rows, start, _ in frames) != [(4, 0), (4, 0), (8, 0), (8, 4)]:
                raise ValueError("missing frozen solo/paired vocabulary projection coverage")
            solo = next(frame for _, rows, _, frame in frames if rows == 4)
            if any(sha(frame["hidden"]) != sha(solo["hidden"]) for _, _, _, frame in frames):
                raise ValueError("focal hidden bytes changed across placements")
            digest = hashlib.sha256()
            reference_digest = hashlib.sha256()
            counts = [0] * len(frames)
            exact_checks = 0
            for start in range(0, 124160, 512):
                end = min(start + 512, 124160)
                tile = weight[rank * 124160 + start:rank * 124160 + end, :].contiguous()
                if tile.dtype != torch.bfloat16:
                    raise ValueError("checkpoint head weight is not BF16")
                digest.update(tile.view(torch.uint8).numpy())
                reference, proof = certify_fp64_bf16_projection(solo["hidden"], tile)
                if proof["failed_coordinates"]:
                    raise ValueError("head reference FP64 rounding could not be certified")
                reference_digest.update(reference.contiguous().view(torch.uint8).numpy())
                exact_checks += proof["exact_rational_checks"]
                for index, (_, _, _, frame) in enumerate(frames):
                    counts[index] += differing(reference, frame["local"][:, start:end])
            if descriptor != {"dtype": "torch.bfloat16", "shape": [124160, 2048], "sha256": digest.hexdigest()}:
                raise ValueError("runtime head shard disagrees with the checkpoint")
            output.append({
                "rank": rank, "weight_sha256": digest.hexdigest(),
                "reference_sha256_tile_order": reference_digest.hexdigest(),
                "certified_words": 4 * 124160, "exact_rational_checks": exact_checks,
                "frames": [
                    {"step": step, "rows": rows, "focal_start": start,
                     "words_different_from_reference": count,
                     "stock_words_different_from_solo": differing(frame["local"], solo["local"])}
                    for (step, rows, start, frame), count in zip(frames, counts, strict=True)
                ],
            })
    return {"rank_shards": output}


def certify_head_pair(weight, rank, left, right):
    """Certify one matched vocabulary input across authenticated native geometries."""
    if rank not in (0, 1) or weight.get_shape() != [248320, 2048]:
        raise ValueError("Unexpected vocabulary shard layout")
    if any(frame[key].shape != shape or frame[key].dtype != torch.bfloat16
           for frame in (left, right)
           for key, shape in (("hidden", (1, 2048)), ("local", (1, 124160)))):
        raise ValueError("Vocabulary pair has an unexpected dtype or row layout")
    if differing(left["hidden"], right["hidden"]):
        raise ValueError("Vocabulary input differs across geometry")

    digest = hashlib.sha256()
    exact = torch.empty_like(left["local"])
    offset = rank * 124160
    for start in range(0, 124160, 512):
        stop = min(start + 512, 124160)
        tile = weight[offset + start:offset + stop].contiguous()
        if tile.dtype != torch.bfloat16:
            raise ValueError("Vocabulary checkpoint weight is not BF16")
        digest.update(tile.view(torch.uint8).numpy())
        reference, proof = certify_fp64_bf16_projection(left["hidden"], tile)
        if proof["failed_coordinates"]:
            raise ValueError("Vocabulary CPU rounding could not be certified")
        exact[:, start:stop] = reference
    if any(frame["weight_sha256"] != digest.hexdigest() for frame in (left, right)):
        raise ValueError("Runtime vocabulary weight does not match checkpoint")
    return exact, {
        "weight_sha256": digest.hexdigest(), "input_sha256": sha(left["hidden"]),
        "reference_sha256": sha(exact), "certified_words": exact.numel(),
        "stock_words_different": differing(left["local"], right["local"]),
        "solo": {"stock_sha256": sha(left["local"]), "differences_vs_reference": differing(left["local"], exact)},
        "mixed": {"stock_sha256": sha(right["local"]), "differences_vs_reference": differing(right["local"], exact)},
    }


def evaluate_next_wire(solo, mixed, frozen_solo, frozen_mixed, checkpoint, destination):
    arms = ((solo, frozen_solo, 6), (mixed, frozen_mixed, 9))
    name = "lm_head.weight"
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    results = {}
    with safe_open(checkpoint / index["weight_map"][name], framework="pt", device="cpu") as source:
        weight = source.get_slice(name)
        if weight.get_shape() != [248320, 2048]:
            raise ValueError("Unexpected vocabulary shard layout")
        for rank in (0, 1):
            frames = []
            for panel, control, step in arms:
                for wave in ("on", "off-before", "off-after"):
                    for suffix in (".json", "-positions.json"):
                        filename = wave + suffix
                        if (panel / filename).read_bytes() != (control / filename).read_bytes():
                            raise ValueError(f"Vocabulary capture changed {wave} wire")
                observer, frozen = panel / "observer", control / "observer"
                for pattern in (f"next-wire-*-causal*-rank-{rank}.json",
                                f"next-wire-decoder-rank-{rank}.json"):
                    for path in frozen.glob(pattern):
                        if (observer / path.name).read_bytes() != path.read_bytes():
                            raise ValueError(f"Vocabulary capture changed {path.name}")
                for path in frozen.glob(f"target-verifier-rank-{rank}-*.json"):
                    now, before = (json.loads((root / path.name).read_text()) for root in (observer, frozen))
                    # Request instances are rebound per run. Compare their evidence and
                    # authenticate the new focal owner against its packet below.
                    now.pop("owner")
                    before.pop("owner")
                    if now != before:
                        raise ValueError(f"Vocabulary capture changed {path.name}")
                name_at_step = f"packet-rank-{rank}-step-{step:03}.json"
                packet, old_packet = (json.loads((root / name_at_step).read_text()) for root in (observer, frozen))
                geometry = ("computed_tokens_host", "graph_mode", "logit_offsets", "padded_rows",
                            "input_hmac", "proposal_hmac", "seed_hmac", "positions",
                            "proposed_drafts", "query_starts", "real_rows", "next_wire_slot")
                verifier = json.loads((observer / f"target-verifier-rank-{rank}-step-{step:03}.json").read_text())
                slot = packet["next_wire_slot"]
                if (any(packet[key] != old_packet[key] for key in geometry)
                        or packet["positions"][packet["query_starts"][slot]] != 56
                        or verifier["owner"] != packet["owners"][slot]):
                    raise ValueError("Unexpected vocabulary witness geometry or owner")
                frame = torch.load(BytesIO(private_bytes(observer / f"next-wire-vocabulary-rank-{rank}.pt",
                                                        512 * 1024)), weights_only=True, map_location="cpu")
                if (set(frame) != {"hidden", "local", "weight_sha256"}
                        or any(frame[k].shape != shape or frame[k].dtype != torch.bfloat16
                               for k, shape in (("hidden", (1, 2048)), ("local", (1, 124160))))
                        or sha(frame["hidden"]) != verifier["first_query_hashes"]["hidden"]):
                    raise ValueError("Vocabulary capture failed verifier binding")
                frames.append(frame)
            exact, results[rank] = certify_head_pair(weight, rank, *frames)
            fd = os.open(destination / f"rank-{rank}.raw", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as out:
                out.write(exact.view(torch.uint8).numpy().tobytes())
    return {"ranks": results}


def next_wire_score_effects(solo, mixed, plan):
    """Compare the sealed full-vocabulary row with stock on each geometry."""
    cells = json.loads((plan / "receipt.json").read_text())["ranks"]
    canonical, stock = [], {"solo": [], "mixed": []}
    for rank in (0, 1):
        cell = cells[str(rank)]
        raw = private_bytes(plan / f"rank-{rank}.raw", 124160 * 2, size=124160 * 2)
        exact = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
        if sha(exact) != cell["reference_sha256"]:
            raise ValueError("Vocabulary reference changed")
        canonical.append(exact)
        for arm, panel in (("solo", solo), ("mixed", mixed)):
            path = panel / "observer" / f"next-wire-vocabulary-rank-{rank}.pt"
            frame = torch.load(BytesIO(private_bytes(path, 512 * 1024)), weights_only=True, map_location="cpu")
            if sha(frame["local"]) != cell[arm]["stock_sha256"]:
                raise ValueError("Stock vocabulary frame changed")
            stock[arm].append(frame["local"].flatten())
    return vocabulary_score_effects(torch.cat(canonical), {arm: torch.cat(rows) for arm, rows in stock.items()})


def vocabulary_score_effects(exact, stock, *, temperature=1.0):
    if not 0 < temperature <= 1:
        raise ValueError("Expected a positive temperature no greater than one")
    scores = exact.double() / temperature
    exact_top = scores.topk(20).indices
    log_exact = scores.log_softmax(dim=0)
    effects = {}
    for arm, native in stock.items():
        if not (torch.isfinite(exact).all() and torch.isfinite(native).all()):
            raise ValueError("Score comparison requires finite vocabulary values")
        native_scores = native.double() / temperature
        log_native = native_scores.log_softmax(dim=0)
        native_top = native_scores.topk(20).indices
        # Relative entropy via the stable pointwise deviance, with the zero-sum
        # first-order probability term removed.
        delta = log_native - log_exact
        effects[arm] = {
            "changed_bf16_words": differing(exact, native),
            "max_absolute_logit_delta": float((scores - native_scores).abs().max()),
            "top1_agrees": bool(exact_top[0] == native_top[0]),
            "top20_order_agrees": torch.equal(exact_top, native_top),
            "canonical_top1_margin": float(scores[exact_top[0]] - scores[exact_top[1]]),
            "stock_top1_margin": float(native_scores[native_top[0]] - native_scores[native_top[1]]),
            "kl_canonical_to_stock": float((log_exact.exp() * (delta.expm1() - delta)).sum()),
            "total_variation": float((log_exact.exp() * delta.expm1().abs()).sum() / 2),
        }
    return effects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(evaluate(args.archive, args.checkpoint), indent=2))


if __name__ == "__main__":
    main()
