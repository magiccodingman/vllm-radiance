"""Certify the three live PLE projection rows against checkpoint BF16 weights."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from safetensors import safe_open
import torch

from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection

PLACEMENTS = {2718: 1294, 2725: 1301}
OFFSETS = (622, 880, 1137)
PREFIX = "model.language_model.layers.1.ple."


def checkpoint_weight(model, piece, width):
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    name = PREFIX + piece + "_proj.weight"
    with safe_open(model / index[name], framework="pt", device="cpu") as stream:
        value = stream.get_tensor(name)
    if value.shape != (width, 2048) or value.dtype != torch.bfloat16:
        raise ValueError("unexpected PLE checkpoint projection descriptor")
    return value


def load_frames(root, rank):
    """Read only bounded trusted scratch frames, with no arbitrary object unpickling."""
    frames = []
    for packed, first in PLACEMENTS.items():
        path = root / f"ple-kv-rank{rank}-m{packed}.pt"
        stat = path.stat()
        if stat.st_mode & 0o077 or stat.st_size > 13 * 1024**2:
            raise ValueError("PLE frame must be private and fit the capture budget")
        frame = torch.load(path, map_location="cpu", weights_only=True)
        if (frame["packed"], frame["rank"], frame["physical"], tuple(frame["offsets"])) != (
                packed, rank, first, OFFSETS):
            raise ValueError("PLE frame geometry or rank changed")
        expected = {"embeddings": (packed, 2048), "key": (3, 8192), "value": (3, 2048)}
        if any(frame[name].shape != shape or frame[name].dtype != torch.bfloat16
               for name, shape in expected.items()):
            raise ValueError("PLE frame has unsupported operands")
        frames.append(frame)
    return frames


def indices(left, right):
    return (left.view(torch.int16) != right.view(torch.int16)).sum(dim=1).tolist()


def assess(root, model):
    weights = {piece: checkpoint_weight(model, piece, width)
               for piece, width in (("key", 8192), ("value", 2048))}
    result = {}
    for rank in (0, 1):
        a, b = load_frames(root, rank)
        a_rows, b_rows = (f["embeddings"][[f["physical"] + row for row in OFFSETS]] for f in (a, b))
        if not torch.equal(a_rows.view(torch.int16), b_rows.view(torch.int16)):
            raise ValueError("focal embedding bytes do not match")
        result[str(rank)] = {}
        for piece, weight in weights.items():
            oracle, certs = certify_tiled_fp64_bf16_projection(a_rows, weight)
            result[str(rank)][piece] = dict(
                compared_words=oracle.numel(),
                rational_checks=sum(item["exact_rational_checks"] for item in certs),
                packed_word_differences=indices(a[piece], b[piece]),
                stock_vs_reference={str(f["packed"]): indices(f[piece], oracle) for f in (a, b)},
                reference_sha256=sha256(oracle.view(torch.uint8).numpy()).hexdigest(),
            )
    return result


def tensor_digest(tensor):
    return sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


def assess_verifier(panel, frozen, model, *, fixture=None):
    """Certify the captured checkpoint-53 PLE decode geometries."""
    waves = ("off-before", "on", "off-after")
    if any((panel / f"{wave}.json").read_bytes() != (frozen / f"{wave}.json").read_bytes()
           for wave in waves):
        raise ValueError("frozen verifier wire changed")
    pieces = {"key": 8192, "value": 2048}
    weights = {piece: checkpoint_weight(model, piece, width) for piece, width in pieces.items()}
    merged_weight = torch.cat(list(weights.values()))
    weight_digest = tensor_digest(merged_weight)
    placements = ((4, 0), (8, 0), (8, 4))
    observer = panel / "observer"
    result = {}
    for rank in (0, 1):
        inputs, outputs = {}, {}
        for rows, start in placements:
            name = f"ple1-kv-rank-{rank}-m{rows}-start{start}"
            path = observer / f"{name}.pt"
            if path.is_symlink() or path.stat().st_mode & 0o077 or path.stat().st_size > 256 * 1024:
                raise ValueError(f"invalid private verifier frame: {name}")
            meta = json.loads((observer / f"{name}.json").read_text())
            frame = torch.load(path, map_location="cpu", weights_only=True)
            suffix = f"rank-{rank}-step-{meta['step']:03}.json"
            layer_path = f"target-layer-{suffix}"
            packet = json.loads((observer / f"packet-{suffix}").read_text())
            layer = json.loads((observer / layer_path).read_text())
            old_layer = json.loads((frozen / "observer" / layer_path).read_text())
            slot = layer["slot"]
            if (meta["rank"] != rank or meta["rows"] != rows or meta["focal_start"] != start
                    or meta["weight_shape"] != list(merged_weight.shape)
                    or meta["weight_stride"] != list(merged_weight.stride())
                    or meta["weight_sha256"] != weight_digest
                    or packet["graph_mode"] != "NONE" or packet["computed_tokens_host"][slot] != 53
                    or packet["query_starts"][slot:slot + 2] != [start, start + 4]
                    or packet["real_rows"] != rows or packet["owners"][slot] != layer["owner"]
                    or layer["sites"] != old_layer["sites"]):
                raise ValueError(f"verifier descriptor or frozen fingerprints changed: {name}")
            tensors = {"input": (2048, "embedding"), "stock": (10240, None)}
            for field, (width, site) in tensors.items():
                tensor = frame[field]
                stride = "output_stride" if field == "stock" else "input_stride"
                if (tensor.shape != (rows, width) or tensor.dtype != torch.bfloat16
                        or list(tensor.stride()) != meta[stride]
                        or tensor_digest(tensor) != meta[f"{field}_sha256"]):
                    raise ValueError(f"invalid verifier tensor {name}/{field}")
                if site and [tensor_digest(row) for row in tensor[start:start + 4]] != layer["sites"][f"ple1.{site}"]:
                    raise ValueError(f"raw tensor does not match frozen {site} receipt")
            label = f"M{rows}@{start}"
            inputs[label] = frame["input"][start:start + 4]
            outputs[label] = dict(zip(pieces, frame["stock"][start:start + 4].split(list(pieces.values()), dim=-1),
                                      strict=True))
            for piece, tensor in outputs[label].items():
                if [tensor_digest(row) for row in tensor] != layer["sites"][f"ple1.{piece}"]:
                    raise ValueError(f"raw stock does not match frozen {piece} receipt")
        solo = inputs["M4@0"]
        if any(tensor_digest(value) != tensor_digest(solo) for value in inputs.values()):
            raise ValueError("focal verifier embedding bytes do not match")
        result[str(rank)] = {}
        reference_pieces = []
        for piece, weight in weights.items():
            oracle, certs = certify_tiled_fp64_bf16_projection(solo, weight)
            reference_pieces.append(oracle)
            stock = {label: arms[piece] for label, arms in outputs.items()}
            result[str(rank)][piece] = dict(
                compared_words=oracle.numel(),
                rational_checks=sum(item["exact_rational_checks"] for item in certs),
                stock_vs_solo={label: indices(value, stock["M4@0"]) for label, value in stock.items()},
                stock_vs_reference={label: indices(value, oracle) for label, value in stock.items()},
                reference_sha256=tensor_digest(oracle),
            )
        if fixture is not None:
            canonical = torch.cat(reference_pieces, dim=-1)
            for rows, start in placements:
                label = f"M{rows}@{start}"
                fixture[(rank, rows, start)] = (
                    inputs[label].clone(), torch.cat(list(outputs[label].values()), dim=-1), canonical,
                )
    return {"checkpoint": 53, "weight_sha256": weight_digest, "ranks": result}


def assess_score_window(run, trace, checkpoint, payload_dir=None):
    """Verify both placements for every decode-row PLE operand in the sealed score window."""
    from io import BytesIO
    import stat

    from qwen_r9700_lab.dense_bf16_certificate import certified_tiles

    if trace["run"] != run.name or not trace["stock_bracket_exact"] or not trace["restored_stream"]["done"]:
        raise ValueError("PLE operands require a verified restored run")
    fingers = trace["ple_operand_fingerprints"]
    positions = tuple(sorted(map(int, fingers)))
    if positions != tuple(range(49, 64)):
        raise ValueError("Incomplete decode position set for the PLE certificate")
    weight = torch.cat([checkpoint_weight(checkpoint, piece, width) for piece, width in (("key", 8192), ("value", 2048))])
    weight_digest = tensor_digest(weight)
    result = {}
    if payload_dir is not None:
        import os

        payload_dir.mkdir(mode=0o700, exist_ok=False)
    root = run / "observer/forced-mode"
    for rank in ("0", "1"):
        operands = {"solo": [], "grouped": []}
        outputs = {"solo": [], "grouped": []}
        for pos in positions:
            for arm, prefix in (("solo", "solo-"), ("grouped", "")):
                path = root / f"{prefix}first-decode-panel-ple-operands-position-{pos}-rank-{rank}.pt"
                meta = path.lstat()
                if not stat.S_ISREG(meta.st_mode) or meta.st_mode & 0o077 or not 0 < meta.st_size <= 32 * 1024:
                    raise ValueError("Invalid private PLE operand frame")
                frame = torch.load(BytesIO(path.read_bytes()), weights_only=True, map_location="cpu")
                verified = fingers[str(pos)][arm][rank]
                if (set(frame) != {"input", "output", "weight_sha256"}
                        or frame["weight_sha256"] != weight_digest
                        or any(frame[key].shape != (n,) or frame[key].dtype != torch.bfloat16
                               or tensor_digest(frame[key]) != verified[site]["sha256"]
                               for key, n, site in (("input", 2048, "ple1.embedding"),
                                                    ("output", 10240, "ple1.packed_kv")))):
                    raise ValueError("PLE operands do not match the authenticated capture")
                operands[arm].append(frame["input"])
                outputs[arm].append(frame["output"])
        left, right = (torch.stack(operands[arm]) for arm in ("solo", "grouped"))
        if not torch.equal(left.view(torch.uint16), right.view(torch.uint16)):
            raise ValueError("PLE placements do not use identical captured embeddings")
        exact = torch.empty((len(positions), 10240), dtype=torch.bfloat16)
        rational_checks = 0
        for start, words, fallback in certified_tiles(left.view(torch.uint16).numpy(), weight.view(torch.uint16).numpy()):
            exact[start:start + len(words)].copy_(torch.from_numpy(words).view(torch.bfloat16))
            rational_checks += fallback
        result[rank] = {
            "certified_words": exact.numel(), "exact_integer_fallback_words": rational_checks,
            "positions": {
                pos: {
                    "exact_sha256": tensor_digest(exact[row]),
                    "input_sha256": tensor_digest(left[row]),
                    "stock_sha256": {arm: tensor_digest(outputs[arm][row]) for arm in outputs},
                    "stock_vs_reference": {arm: [int((outputs[arm][row][band].view(torch.int16)
                                                      != exact[row][band].view(torch.int16)).sum())
                                                 for band in (slice(0, 8192), slice(8192, None))]
                                           for arm in outputs},
                    "stock_placement_difference": [
                        int((outputs["solo"][row][band].view(torch.int16)
                             != outputs["grouped"][row][band].view(torch.int16)).sum())
                        for band in (slice(0, 8192), slice(8192, None))
                    ],
                }
                for row, pos in enumerate(positions)
            },
        }
        if payload_dir is not None:
            payload = torch.stack(outputs["solo"]).contiguous().view(torch.uint8).numpy().tobytes()
            fd = os.open(payload_dir / f"ple-stock-solo-rank-{rank}.raw",
                         os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
    return {"run": run.name, "weight_sha256": weight_digest, "bands": ["key", "value"],
            "identical_focal_operands": True, "ranks": result, "restored_stream": trace["restored_stream"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--frozen-verifier-panel", type=Path)
    parser.add_argument("--write-verifier-fixture", type=Path)
    parser.add_argument("--score-window-trace", type=Path)
    parser.add_argument("--write-score-window-stock", type=Path)
    args = parser.parse_args()
    if args.score_window_trace:
        torch.set_num_threads(2)
        print(json.dumps(assess_score_window(args.capture_dir, json.loads(args.score_window_trace.read_text()),
                                             args.checkpoint, args.write_score_window_stock), indent=2))
        raise SystemExit(0)
    if args.write_verifier_fixture and not args.frozen_verifier_panel:
        parser.error("the fixture requires a frozen verifier panel")
    fixture = {} if args.write_verifier_fixture else None
    result = (assess_verifier(args.capture_dir, args.frozen_verifier_panel, args.checkpoint, fixture=fixture)
              if args.frozen_verifier_panel else assess(args.capture_dir, args.checkpoint))
    if fixture is not None:
        import os

        fd = os.open(args.write_verifier_fixture, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            torch.save(fixture, stream)
    print(json.dumps(result, indent=2))
