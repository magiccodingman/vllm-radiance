"""Measure score drift across an authenticated shared decoding history."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from assess_first_decode_boundaries import read
from assess_grouped_hc_down_exact import private_bytes
from replay_lm_head_reference import vocabulary_score_effects

VOCAB = 248320


def compare(arms, frozen):
    files = {}
    for mode, run in arms.items():
        report = read(run / "mode-results.json")
        if report != frozen[mode] or report["committed"] != 16:
            raise ValueError(f"{mode} changed the frozen forced history or logits")
        if (run / "exit-status.txt").read_text().strip() != "0":
            raise ValueError(f"{mode} did not exit successfully")
        stream = read(run / "restored-stream.json")
        if not stream["done"] or stream["content_chunks"] < 1 or stream["finish_events"] != 1:
            raise ValueError(f"{mode} did not restore the experimental stream")
        directory = run / "observer/forced-mode"
        files[mode] = {position: directory / f"raw-position-{position}.bf16"
                       for position in [row["position"] for row in report["rows"]]}
        if set(directory.glob("raw-position-*.bf16")) != set(files[mode].values()):
            raise ValueError(f"{mode} score window is incomplete or contains an unadmitted row")

    rows = []
    for serial, multi in zip(frozen["mtp0"]["rows"], frozen["mtp"]["rows"], strict=True):
        position = serial["position"]
        if position != multi["position"]:
            raise ValueError("Score rows are not aligned by logical history")
        vectors = []
        for mode, record in (("mtp0", serial), ("mtp", multi)):
            raw = private_bytes(files[mode][position], 2 * VOCAB, size=2 * VOCAB)
            if hashlib.sha256(raw).hexdigest() != record["sha256"]:
                raise ValueError(f"{mode} raw scores changed at position {position}")
            vectors.append(torch.frombuffer(bytearray(raw), dtype=torch.bfloat16))
        left, right = vectors
        rows.append(dict(
            position=position, verification_rows=multi["native_rows_for_request"],
            raw_exact=serial["sha256"] == multi["sha256"],
            effects={f"{temperature:g}": vocabulary_score_effects(
                left, {"mtp": right}, temperature=temperature
            )["mtp"] for temperature in (1.0, 0.6)},
        ))
    summary = {
        key: dict(max_total_variation=max(r["effects"][key]["total_variation"] for r in rows),
                  max_kl=max(r["effects"][key]["kl_canonical_to_stock"] for r in rows),
                  top1_changes=sum(not r["effects"][key]["top1_agrees"] for r in rows),
                  top20_order_changes=sum(not r["effects"][key]["top20_order_agrees"] for r in rows))
        for key in ("1", "0.6")
    }
    return dict(history_sha256=frozen["mtp"]["history_sha256"],
                runs={m: r.name for m, r in arms.items()}, samples=rows, summary=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zero_draft", type=Path)
    parser.add_argument("three_drafts", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    frozen = {m: read(root / f"a12-forced-stock-{suffix}-capture.json")["arms"][m]["capture"]
              for m, suffix in (("mtp0", "mtp0"), ("mtp", "mode"))}
    if frozen["mtp0"]["history_sha256"] != frozen["mtp"]["history_sha256"]:
        raise ValueError("The frozen score controls do not share a token history")
    torch.set_num_threads(2)
    print(json.dumps(compare({"mtp0": args.zero_draft, "mtp": args.three_drafts}, frozen), indent=2))
