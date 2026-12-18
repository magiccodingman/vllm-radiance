"""Qualify the first verification head discrepancy against checkpoint arithmetic."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path

from safetensors import safe_open
import torch

from assess_first_decode_boundaries import grade, read
from assess_grouped_hc_down_exact import private_bytes
from replay_lm_head_reference import certify_head_pair, sha, vocabulary_score_effects


def capture(arms, checkpoint, expected, frozen, locator, out):
    observations = {m: read(r / "mode-results.json") for m, r in arms.items()}
    frames = {m: r / "observer/forced-mode" for m, r in arms.items()}
    decoder, heads = (
        {m: {i: read(d / f"{prefix}-rank-{i}.json") for i in (0, 1)} for m, d in frames.items()}
        for prefix in ("first-decode", "first-decode-head")
    )
    evidence = grade(frozen, observations, decoder, heads=heads, prior=locator["traces"])
    if evidence["ranks"] != expected["ranks"] or evidence["position"] != expected["position"]:
        raise ValueError("Operand capture moved the frozen divergence boundary")
    index = read(checkpoint / "model.safetensors.index.json")
    config = read(checkpoint / "config.json")
    config = config.get("text_config", config)
    vocab = config["vocab_size"]
    name = "lm_head.weight"
    certifications, canonical = {}, []
    local = {m: [] for m in arms}
    with safe_open(checkpoint / index["weight_map"][name], framework="pt", device="cpu") as source:
        for rank in (0, 1):
            pair = []
            for mode in ("mtp0", "mtp"):
                previous = expected["heads"][mode][str(rank)]
                if heads[mode][rank] != previous:
                    raise ValueError(f"{mode} rank {rank} lost its frozen local vocabulary hashes")
                blob = private_bytes(frames[mode] / f"first-decode-operands-rank-{rank}.pt", 512 * 1024)
                frame = torch.load(BytesIO(blob), weights_only=True, map_location="cpu")
                if set(frame) != {"hidden", "local", "weight_sha256"}:
                    raise ValueError("Unexpected serialized vocabulary frame fields")
                for site, key in (("head.input", "hidden"), ("head.local", "local")):
                    fingerprint = previous["boundaries"][site]
                    if (sha(frame[key]) != fingerprint["sha256"]
                            or list(frame[key].shape) != [1, *fingerprint["shape"]]
                            or str(frame[key].dtype) != fingerprint["dtype"]):
                        raise ValueError(f"{mode} rank {rank} retained {site} disagrees with its receipt")
                pair.append(frame)
                local[mode].append(frame["local"].flatten())
            exact, certifications[rank] = certify_head_pair(source.get_slice(name), rank, *pair)
            canonical.append(exact.flatten())

    full = {m: torch.cat(rows)[:vocab] for m, rows in local.items()}
    for mode, logits in full.items():
        if sha(logits) != observations[mode]["rows"][1]["sha256"]:
            raise ValueError(f"Reassembled {mode} shards disagree with full pre-sampling logits")
    effects = vocabulary_score_effects(torch.cat(canonical)[:vocab], full)
    stock_delta = vocabulary_score_effects(full["mtp0"], {"mtp": full["mtp"]})["mtp"]
    for rank, tensor in enumerate(canonical):
        fd = os.open(out / f"rank-{rank}.raw", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(tensor.view(torch.uint8).numpy().tobytes())
    return dict(position=evidence["position"], history_sha256=evidence["history_sha256"],
                vocab_size=vocab, runs={m: r.name for m, r in arms.items()}, ranks=certifications,
                stock_vs_reference=effects, multirow_vs_serial=stock_delta,
                rank_assembly_matches_raw_logits=True)


def capture_grouped(run, baseline_run, current, baseline, checkpoint, out, *, target_position=None):
    if (current["run"] != run.name or baseline["run"] != baseline_run.name
            or not current["stock_bracket_exact"]
            or current["focal_logit_sha256"] != baseline["focal_logit_sha256"]
            or current["remaining_boundaries"] != baseline["remaining_boundaries"]
            or current["qsa31_receipts"] != baseline["qsa31_receipts"]
            or current["position"] != baseline["position"]):
        raise ValueError("Vocabulary capture changed the frozen Block 31 result")
    focal_position = current["position"]
    position = str(focal_position if target_position is None else target_position)
    final_prefill = int(position) == focal_position - 1
    successor = int(position) == focal_position + 1
    second_successor = int(position) == focal_position + 2
    panel_capture = final_prefill or successor or second_successor
    if int(position) != focal_position and not panel_capture:
        raise ValueError("Vocabulary capture is scoped to the focal score and adjacent held-out positions")
    if successor and (len(current["gdn38_receipts"]) != 4
                      or current["gdn38_receipts"] != baseline["gdn38_receipts"]):
        raise ValueError("Successor vocabulary capture changed the Block 38 replay")
    if second_successor and (len(current["qsa39_successor_receipts"]) != 4
                             or current["qsa39_successor_receipts"] != baseline["qsa39_successor_receipts"]):
        raise ValueError("Position 51 head capture changed the Block 39 replay")
    if panel_capture and (current["score_window"] != baseline["score_window"]
                          or current["hc0_causal_receipts"] != baseline["hc0_causal_receipts"]):
        raise ValueError("Vocabulary capture changed the complete frozen score window")
    return certify_captured_panel_head(run, baseline_run, current["focal_logit_sha256"], checkpoint, out,
                                      focal_position=focal_position, target_position=int(position))


def certify_captured_panel_head(run, baseline_run, focal_logit_sha256, checkpoint, out, *,
                                focal_position, target_position):
    """Authenticate the selected score row and independently certify every vocabulary word."""
    position = str(target_position)
    final_prefill = target_position == focal_position - 1
    successor = target_position == focal_position + 1
    second_successor = target_position == focal_position + 2
    panel_capture = final_prefill or successor or second_successor
    if target_position != focal_position and not panel_capture:
        raise ValueError("Unsupported vocabulary score position")
    name = "lm_head.weight"
    index = read(checkpoint / "model.safetensors.index.json")
    config = read(checkpoint / "config.json")
    vocab = config.get("text_config", config)["vocab_size"]
    root = run / "observer/forced-mode"
    previous = baseline_run / "observer/forced-mode"
    local = {"solo": [], "grouped": []}
    canonical = []
    ranks = {}
    with safe_open(checkpoint / index["weight_map"][name], framework="pt", device="cpu") as source:
        for rank in (0, 1):
            frames = []
            for arm, prefix, rows in (("solo", "solo-", 4), ("grouped", "", 8)):
                receipt_name = (f"{prefix}first-decode-panel-head-position-{position}-rank-{rank}.json"
                                if panel_capture else f"{prefix}first-decode-head-rank-{rank}.json")
                if final_prefill:
                    rows = 1 if arm == "solo" else 2
                receipt = read(root / receipt_name)
                if (receipt != read(previous / receipt_name)
                        or (receipt["rank"], receipt["native_rows"], receipt["index"], str(receipt["position"]))
                        != (rank, rows, 2 if second_successor else int(successor), position)):
                    raise ValueError("Vocabulary capture changed the frozen rank and physical row")
                blob = private_bytes(root / f"{prefix}first-decode-operands-rank-{rank}.pt", 512 * 1024)
                frame = torch.load(BytesIO(blob), weights_only=True, map_location="cpu")
                if set(frame) != {"hidden", "local", "weight_sha256"}:
                    raise ValueError("Unexpected serialized vocabulary frame fields")
                if panel_capture:
                    path = root / f"{prefix}first-decode-panel-head-operands-position-{position}-rank-{rank}.pt"
                    captured = torch.load(BytesIO(private_bytes(path, 512 * 1024)),
                                          weights_only=True, map_location="cpu")
                    if set(captured) != {"hidden", "local"}:
                        raise ValueError("Unexpected score-window vocabulary frame fields")
                    frame = dict(captured, weight_sha256=frame["weight_sha256"])
                for site, key in (("head.input", "hidden"), ("head.local", "local")):
                    fingerprint = receipt["boundaries"][site]
                    if (sha(frame[key]) != fingerprint["sha256"]
                            or list(frame[key].shape) != [1, *fingerprint["shape"]]
                            or str(frame[key].dtype) != fingerprint["dtype"]):
                        raise ValueError(f"{arm} rank {rank} vocabulary operand disagrees with receipt")
                frames.append(frame)
                local[arm].append(frame["local"].flatten())
            exact, ranks[rank] = certify_head_pair(source.get_slice(name), rank, *frames)
            canonical.append(exact.flatten())
    full = {arm: torch.cat(shards)[:vocab] for arm, shards in local.items()}
    for arm, logits in full.items():
        if sha(logits) != focal_logit_sha256[arm][position]:
            raise ValueError(f"{arm} TP shards do not match frozen raw logits")
    effects = vocabulary_score_effects(torch.cat(canonical)[:vocab], full)
    out.mkdir(mode=0o700, exist_ok=False)
    for rank, tensor in enumerate(canonical):
        fd = os.open(out / f"rank-{rank}.raw", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(tensor.view(torch.uint8).numpy().tobytes())
    for rank, tensor in enumerate(local["solo"]):
        fd = os.open(out / f"stock-solo-rank-{rank}.raw", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return dict(run=run.name, baseline=baseline_run.name, position=int(position), vocab_size=vocab,
                ranks=ranks, stock_vs_reference=effects, rank_assembly_matches_raw_logits=True,
                weight_fingerprint_position=focal_position,
                stock_placement_delta=vocabulary_score_effects(full["solo"], {"grouped": full["grouped"]})["grouped"])


def certify_position48_after_mlp14(run, baseline, original, block10_before, mlp14_passive, checkpoint, out):
    """Compare the frozen prefill vocabulary row in two fully graded runs."""
    from assess_grouped_first_qkv_intervention import assess_mlp14_causal

    hashes = {}
    for candidate in (run, baseline):
        trace = assess_mlp14_causal(candidate, original, block10_before, mlp14_passive)
        if 48 not in trace["different_logit_positions"]:
            raise ValueError("The selected prefill vocabulary mismatch did not reproduce")
        root = candidate / "observer/forced-mode"
        solo = read(root / "solo-trace-score.json")
        bracket = read(root / "peer-bracket.json")
        grouped, = [row for row in bracket["prepared"].values() if row["history_sha256"] == solo["history_sha256"]]
        hashes[candidate] = {arm: {str(row["position"]): row["sha256"] for row in value["rows"]}
                             for arm, value in (("solo", solo), ("grouped", grouped))}
    if hashes[run] != hashes[baseline]:
        raise ValueError("The prefill head certification requires the same full score window in both captures")
    return certify_captured_panel_head(run, baseline, hashes[run], checkpoint, out,
                                       focal_position=49, target_position=48)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zero_draft", type=Path)
    parser.add_argument("three_drafts", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--grouped-control", nargs=2, type=Path, metavar=("CURRENT_GRADE", "BASELINE_GRADE"))
    parser.add_argument("--grouped-position", type=int)
    args = parser.parse_args()
    if args.grouped_control:
        torch.set_num_threads(2)
        print(json.dumps(capture_grouped(
            args.zero_draft, args.three_drafts, *(read(path) for path in args.grouped_control),
            args.checkpoint, args.out, target_position=args.grouped_position,
        ), indent=2))
        raise SystemExit(0)
    root = Path(__file__).resolve().parent
    frozen = {m: read(root / f"a12-forced-stock-{suffix}-capture.json")["arms"][m]["capture"]
              for m, suffix in (("mtp0", "mtp0"), ("mtp", "mode"))}
    torch.set_num_threads(2)
    result = capture(
        {"mtp0": args.zero_draft, "mtp": args.three_drafts}, args.checkpoint,
        read(root / "a12-first-decode-head.json"), frozen,
        read(root / "a12-first-decode-boundaries.json"), args.out,
    )
    print(json.dumps(result, indent=2))
