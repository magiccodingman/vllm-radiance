"""Propagate the archived layer-13 norm delta through checkpoint projections on CPU."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

from safetensors import safe_open
import torch

from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import differing, sha


FIXTURE_SHA256 = "37c18408f2ad53eb25e35f20742f80bdea4bb9f7eb8f6aa5253b40b7dc35ea04"


def fixture_panels(blob):
    if len(blob) > 1024**2 or sha256(blob).hexdigest() != FIXTURE_SHA256:
        raise ValueError("unexpected archived normalization fixture")
    fixture = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    solo_record, solo = fixture[4]
    mixed_record, mixed = fixture[8]
    start = mixed_record["slot"] * 4
    focal = slice(start, start + 4)
    if any(record["rank"] != 1 or record["activation"] != "sigmoid"
           for record in (solo_record, mixed_record)):
        raise ValueError("unexpected normalization fixture descriptor")
    if any(sha(solo[key]) != sha(mixed[key][focal]) for key in ("x", "z")):
        raise ValueError("archived focal operands differ")
    if sha(solo["weight"]) != sha(mixed["weight"]) or solo_record["epsilon"] != mixed_record["epsilon"]:
        raise ValueError("archived normalization parameters differ")
    x, z, norm_weight = (solo[key].double() for key in ("x", "z", "weight"))
    independent = (x * (x.square().mean(-1, keepdim=True) + solo_record["epsilon"]).rsqrt()
                   * norm_weight * z.sigmoid()).to(torch.bfloat16)
    if sha(independent) != sha(solo["stock"]):
        raise ValueError("archived solo result failed the independent norm reference")
    panels = [solo["stock"].flatten(1), mixed["stock"][focal].flatten(1)]
    changed = differing(*panels)
    if changed != 1:
        raise ValueError("expected the authenticated one-word norm difference")
    return panels, mixed["stock"].flatten(1), start


def projection_weight(checkpoint, layer, rank):
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    component = "self_attn.o_proj" if layer in (3, 7, 11, 15, 19, 23) else "linear_attn.out_proj"
    key = f"model.language_model.layers.{layer}.{component}.weight"
    with safe_open(checkpoint / index[key], framework="pt", device="cpu") as source:
        view = source.get_slice(key)
        if view.get_shape() != [2048, 4096]:
            raise ValueError("unexpected output projection shape")
        weight = view[:, rank*2048:(rank+1)*2048].contiguous()
    if weight.dtype != torch.bfloat16:
        raise ValueError("unexpected output projection precision")
    return weight


def evaluate(blob, checkpoint):
    panels, _, _ = fixture_panels(blob)
    responses = {}
    for layer in (0, 13, 30, 38):
        weight = projection_weight(checkpoint, layer, 1)
        values, proofs = certify_tiled_fp64_bf16_projection(torch.cat(panels), weight)
        solo_output, mixed_output = values.split(4)
        # A controlled sum with a fixed other-rank contribution. The archived
        # activation belongs to rank 1, so reuse on rank 0 is synthetic.
        other_weight = projection_weight(checkpoint, layer, 0)
        other, other_proofs = certify_tiled_fp64_bf16_projection(panels[0], other_weight)
        solo_sum = (other.float() + solo_output.float()).to(torch.bfloat16)
        mixed_sum = (other.float() + mixed_output.float()).to(torch.bfloat16)
        responses[layer] = {
            "rank": 1, "weight_sha256": sha(weight),
            "reference_words": sum(row["words"] for row in proofs),
            "differing_words_by_row": [differing(a, b) for a, b in zip(solo_output, mixed_output, strict=True)],
            "max_abs_delta": float((solo_output.double() - mixed_output.double()).abs().max()),
            "synthetic_other_rank": {
                "weight_sha256": sha(other_weight),
                "certified_words": sum(row["words"] for row in other_proofs),
                "reduced_differing_words_by_row": [
                    differing(a, b) for a, b in zip(solo_sum, mixed_sum, strict=True)
                ],
                "max_abs_delta": float((solo_sum.double() - mixed_sum.double()).abs().max()),
            },
        }
    return {"fixture_sha256": FIXTURE_SHA256, "checkpoint": checkpoint.name,
            "source_activation_layer": 13, "normalized_differing_words": differing(*panels),
            "hypothetical_rank_local_output_projection": responses}


def evaluate_live(archive, checkpoint, layer=30, *, fixture=None):
    panels = []
    collective = {}
    prefix = {2: "gdn", 3: "qsa", 5: "gdn5", 6: "gdn6", 7: "qsa7", 8: "gdn8", 10: "gdn10", 11: "qsa11", 12: "gdn12", 13: "gdn13", 14: "gdn14", 15: "qsa15", 16: "gdn16", 17: "gdn17", 18: "gdn18", 19: "qsa19", 20: "gdn20", 21: "gdn21", 22: "gdn22", 23: "qsa23", 24: "gdn24", 25: "gdn25", 26: "gdn26", 30: "gdn30"}[layer]
    for rank in (0, 1):
        weight = projection_weight(checkpoint, layer, rank)
        solo = None
        for rows, start in ((4, 0), (8, 0), (8, 4)):
            family = "qsa" if layer in (3, 7, 11, 15, 19, 23) else "gdn"
            stem = f"{family}{layer}-out-rank-{rank}-m{rows}-start{start}"
            meta = json.loads((archive / f"{stem}.json").read_text())
            frame_path = archive / f"{stem}.pt"
            if layer in (2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26) and (frame_path.is_symlink() or frame_path.stat().st_mode & 0o077):
                raise ValueError("verifier output projection frame must be private")
            blob = frame_path.read_bytes()
            if len(blob) > 256 * 1024:
                raise ValueError("live projection frame exceeds the bounded capture")
            frame = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
            inputs, stock = frame["input"], frame["stock"]
            if (set(frame) != {"input", "stock"} or meta["rank"] != rank
                    or meta["rows"] != rows or meta["focal_start"] != start
                    or meta["stock_focal_only"] is not True
                    or tuple(meta["weight_shape"]) != tuple(weight.shape)
                    or meta["weight_sha256"] != sha(weight)
                    or inputs.shape != (rows, weight.shape[1])
                    or stock.shape != (4, weight.shape[0])
                    or any(t.dtype != torch.bfloat16 for t in (inputs, stock))
                    or any(meta[f"{key}_sha256"] != sha(tensor) for key, tensor in frame.items())):
                raise ValueError(f"invalid runtime operand or checkpoint identity for {stem}")
            capture = archive / f"target-layer-rank-{rank}-step-{meta['step']:03}.json"
            record = json.loads(capture.read_text())
            sites = record["sites"]
            if layer in (2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26):
                packet = json.loads((archive / f"packet-rank-{rank}-step-{meta['step']:03}.json").read_text())
                slot = record["slot"]
                if (packet["rank"] != rank or packet["real_rows"] != rows
                        or packet["computed_tokens_host"][slot] != 53
                        or packet["query_starts"][slot:slot + 2] != [start, start + 4]
                        or packet["owners"][slot] != record["owner"]):
                    raise ValueError("output capture changed its verifier placement")
            focal = inputs[start:start + 4]
            input_site = f"{prefix}.projection-input" if layer in (3, 7, 11, 15, 19, 23) else f"{prefix}.normalized"
            if ([sha(row) for row in focal] != sites[input_site]
                    or [sha(row) for row in stock] != sites[f"{prefix}.out_local"]):
                raise ValueError(f"operand payload differs from observer hashes for {stem}")
            if solo is None:
                solo = focal, stock
                solo_exact, solo_proof = certify_tiled_fp64_bf16_projection(focal, weight)
            focal_matches_solo = torch.equal(focal.view(torch.int16), solo[0].view(torch.int16))
            if not focal_matches_solo and (layer not in (5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26) or fixture is not None):
                raise ValueError(f"paired focal operands changed for {stem}")
            exact, proof = ((solo_exact, solo_proof) if focal_matches_solo else
                            certify_tiled_fp64_bf16_projection(focal, weight))
            if fixture is not None:
                fixture[(rank, rows, start)] = (focal.clone(), stock, exact)
            if layer in (2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26):
                collective.setdefault((rows, start), []).append((stock, exact, sites[f"{prefix}.out_reduced"]))
            panels.append({
                "rank": rank, "rows": rows, "focal_start": start,
                "weight_sha256": meta["weight_sha256"],
                "certified_words": sum(tile["words"] for tile in proof),
                "exact_words_different_from_stock": differing(exact, stock),
                "stock_words_different_from_solo": differing(solo[1], stock),
                "reference_rows_sha256": [sha(row) for row in exact],
                **({"focal_matches_solo": focal_matches_solo,
                    "reference_words_different_from_solo": differing(exact, solo_exact)} if layer in (5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26) else {}),
            })
    report = {"activation_origin_layer": layer, "checkpoint": checkpoint.name, "panels": panels}
    if collective:
        reductions = []
        for (rows, start), ((stock0, exact0, observed0), (stock1, exact1, observed1)) in collective.items():
            stock_sum = (stock0.float() + stock1.float()).to(torch.bfloat16)
            reference_sum = (exact0.float() + exact1.float()).to(torch.bfloat16)
            hashes = [sha(row) for row in stock_sum]
            if hashes != observed0 or hashes != observed1:
                raise ValueError(f"stock TP sum does not reproduce live output at M{rows}@{start}")
            reductions.append({"rows": rows, "focal_start": start, "stock_sum_exact": True,
                               "reference_sum_sha256": sha(reference_sum),
                               "reference_sum_rows": [sha(row) for row in reference_sum],
                               "reference_sum_words_different_from_stock": differing(reference_sum, stock_sum)})
        report["collective"] = reductions
    if layer in (3, 7, 11):
        report["packed_qkv"] = evaluate_qsa_qkv(archive, checkpoint, layer)
    return report


def evaluate_qsa_qkv(archive, checkpoint, layer, *, fixture=None):
    from replay_qsa3_qkv import checkpoint_qkv

    prefix = "qsa" if layer == 3 else f"qsa{layer}"
    ranks = {}
    for rank in (0, 1):
        weight = checkpoint_qkv(checkpoint, rank, layer=layer)
        weight_hash = sha(weight)
        reports = []
        solo_input = solo_stock = exact = None
        for rows, start in ((4, 0), (8, 0), (8, 4)):
            name = f"qsa{layer}-qkv-rank-{rank}-m{rows}-start{start}"
            path = archive / f"{name}.pt"
            if path.is_symlink() or path.stat().st_mode & 0o077 or path.stat().st_size > 256 * 1024:
                raise ValueError("invalid private QSA QKV capture")
            meta = json.loads((archive / f"{name}.json").read_text())
            frame = torch.load(path, map_location="cpu", weights_only=True)
            suffix = f"rank-{rank}-step-{meta['step']:03}.json"
            packet = json.loads((archive / f"packet-{suffix}").read_text())
            trace = json.loads((archive / f"target-layer-{suffix}").read_text())
            slot = trace["slot"]
            if (meta["weight_sha256"] != weight_hash or meta["weight_shape"] != list(weight.shape)
                    or (meta["rank"], meta["rows"], meta["focal_start"]) != (rank, rows, start)
                    or packet["computed_tokens_host"][slot] != 53
                    or packet["owners"][slot] != trace["owner"]
                    or packet["query_starts"][slot:slot + 2] != [start, start + 4]
                    or packet["real_rows"] != rows or packet["rank"] != rank):
                raise ValueError("QSA QKV frame failed checkpoint or placement authentication")
            for field, width in (("input", 2048), ("stock", 4608)):
                tensor = frame[field]
                if (tensor.shape != (rows, width) or tensor.dtype != torch.bfloat16
                        or sha(tensor) != meta[f"{field}_sha256"]):
                    raise ValueError(f"QSA QKV frame has invalid {field} payload")
            focal, stock = (frame[key][start:start + 4] for key in ("input", "stock"))
            if ([sha(row) for row in focal] != trace["sites"][f"{prefix}.input"]
                    or [sha(row) for row in stock] != trace["sites"][f"{prefix}.raw-qkv"]):
                raise ValueError("QSA QKV frame differs from frozen observer fingerprints")
            if solo_input is None:
                solo_input, solo_stock = focal, stock
                solo_exact, proof = certify_tiled_fp64_bf16_projection(focal, weight)
            input_difference = differing(focal, solo_input)
            if input_difference and (layer not in (7, 19) or fixture is not None):
                raise ValueError("QSA QKV focal input differs across geometries")
            exact = certify_tiled_fp64_bf16_projection(focal, weight)[0] if input_difference else solo_exact
            pieces = {"q_and_gate": slice(0, 4096), "k": slice(4096, 4352), "v": slice(4352, 4608)}
            if fixture is not None:
                preserved_start = {15: 4352, 19: 4608, 23: 4352}.get(layer, 4096)
                preserved = stock[:, preserved_start:]
                if input_difference or any(differing(preserved, other[:, preserved_start:])
                                           for other in (solo_stock, exact)):
                    raise ValueError("QSA replay requires exact preserved slices and identical inputs")
                replacement = stock.clone()
                replacement[:, :preserved_start].copy_(exact[:, :preserved_start])
                fixture[(rank, rows, start)] = (focal.clone(), stock.clone(), replacement)

            reports.append({
                "rows": rows, "focal_start": start,
                **({"input_words_different_from_solo": input_difference} if layer in (7, 19) else {}),
                "stock_vs_solo": {key: differing(stock[:, sec], solo_stock[:, sec]) for key, sec in pieces.items()},
                "stock_vs_reference": {key: differing(stock[:, sec], exact[:, sec]) for key, sec in pieces.items()},
            })
        ranks[str(rank)] = {"weight_sha256": weight_hash,
                           "certified_words": sum(tile["words"] for tile in proof),
                           "placements": reports}
    return ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--live-archive", type=Path)
    parser.add_argument("--layer", type=int, choices=(2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 30), default=30)
    parser.add_argument("--write-verifier-fixture", type=Path)
    parser.add_argument("--write-qsa-q-gate-fixture", type=Path)
    args = parser.parse_args()
    if args.write_qsa_q_gate_fixture:
        if not args.live_archive or args.layer != 11 or args.write_verifier_fixture:
            parser.error("the Q-and-gate fixture requires the layer-11 live archive")
        import os

        torch.set_num_threads(2)
        fixture = {}
        result = evaluate_qsa_qkv(args.live_archive, args.checkpoint, 11, fixture=fixture)
        fd = os.open(args.write_qsa_q_gate_fixture, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            torch.save(fixture, stream)
        print(json.dumps(result, indent=2))
        return
    if args.write_verifier_fixture and not (args.live_archive and args.layer in (2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26)):
        parser.error("the sealed fixture requires a supported live verifier archive")
    fixture = {} if args.write_verifier_fixture else None
    torch.set_num_threads(2)
    if args.live_archive:
        result = evaluate_live(args.live_archive, args.checkpoint, args.layer, fixture=fixture)
    else:
        result = evaluate(sys.stdin.buffer.read(1024**2 + 1), args.checkpoint)
    if fixture is not None:
        import os

        fd = os.open(args.write_verifier_fixture, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            torch.save(fixture, stream)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
