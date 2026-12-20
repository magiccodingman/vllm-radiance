"""Assess masked Qwen3.8 all-layer causal scope without exporting raw wire data."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from assess_qwen38_attention_trace import focal_record, focal_value
from assess_qwen38_attention_substitution import logits_row
from prepare_qwen38_all_layer_window import MOUNTED, ARCHIVED_WIRES


def assess(root, prior, target):
    actual = root / "capture/mtp"
    original = target / "capture/control"
    pair = prior / "capture/mtp"
    wire = json.loads((root / "mtp.json").read_text())
    if (
        (root / "exit-status.txt").read_text().strip() != "0"
        or sha256((root / "target/ie026_native_layers.py").read_bytes()).hexdigest()
        != MOUNTED
        or wire["fixture_digest"]
        != "6c2fafeda1863808856c7bcc0f97ff50421ebe8581d822930329a940a7e15e41"
        or wire["unmarked_stock_exact"] is not True
    ):
        raise ValueError(
            "window did not finish with frozen unmarked control and installed probe"
        )
    archive = root.parent / "ie026-qwen38-mtp-localize-zTP02K03/control.private.json"
    if sha256(archive.read_bytes()).hexdigest() != ARCHIVED_WIRES[archive.name]:
        raise ValueError("independent target wire checksum differs")
    expected = json.loads(archive.read_text())[wire["fixture_digest"]]["initial"]
    marked = json.loads((root / "mtp.private.json").read_text())
    if any(
        len(control[field]) != 48
        for control in (expected, marked)
        for field in ("ids", "chosen", "top")
    ):
        raise ValueError("incomplete scored wires")
    changes = {
        field: [
            i
            for i, (a, b) in enumerate(zip(marked[field], expected[field], strict=True))
            if a != b
        ]
        for field in ("ids", "chosen", "top")
    }
    changes["top_membership"] = [
        i
        for i, (a, b) in enumerate(zip(marked["top"], expected["top"], strict=True))
        if set(a) != set(b)
    ]
    if len(changes["ids"]) != 48 - wire["archive"]["control"]["token_agreement"]:
        raise ValueError("raw token agreement differs from wire receipt")
    reports = []
    for r in range(2):
        layers = [
            focal_record(p / f"layers-rank{r}.jsonl") for p in (actual, original, pair)
        ]
        state = focal_record(
            actual / f"gdn0-rank{r}.jsonl", state="batched_paged_verifier"
        )
        sites = state["states"]["batched_paged_verifier"]
        if (
            any(
                row["rank"] != r or set(row["layers"]) != {str(i) for i in range(64)}
                for row in layers
            )
            or state["rank"] != r
            or layers[0]["step"] != state["step"]
            or layers[0]["positions"] != state["positions"]
            or state["positions"] != [14]
            or set(sites) != {str(i) for i in range(3, 64, 4)}
        ):
            raise ValueError("rank, marked-step or site coverage disagreement")
        differences = {}
        for site, v in sites.items():
            a, b = v["stock_outputs"], v["paged_outputs"]
            if (
                len(a) != 4
                or len(b) != 4
                or any(not re.fullmatch("[0-9a-f]{64}", s) for s in (*a, *b))
            ):
                raise ValueError("invalid four-row output fingerprints")
            differences[site] = [idx for idx in range(4) if a[idx] != b[idx]]
        decoded = [
            [
                focal_value(row["layers"][str(i)], row["positions"].index(14))
                for i in range(64)
            ]
            for row in layers
        ]
        if not decoded[0][:3] == decoded[1][:3] == decoded[2][:3]:
            raise ValueError("pre-intervention decoder boundary changed")
        logits = [
            logits_row(p / f"rank{r}.jsonl", row["step"])
            for p, row in zip((actual, original, pair), layers, strict=True)
        ]
        comparisons = {}
        for idx, label in ((1, "target_only"), (2, "historical_two_layer")):
            comparisons[label] = dict(
                unequal_layers=[
                    i for i in range(64) if decoded[0][i] != decoded[idx][i]
                ],
                focal_matches={
                    k: logits[0][k] == logits[idx][k]
                    for k in ("hidden_sha256", "logits_sha256", "top_ids", "top_scores")
                },
            )
        reports.append(
            dict(
                rank=r,
                marked_step=state["step"],
                stock_paged_differing_local_rows=differences,
                comparisons=comparisons,
            )
        )
    return dict(
        window=root.name,
        prior=prior.name,
        target=target.name,
        wire=wire,
        ranks=reports,
        changed_output_indices_vs_target=changes,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "prior", "target"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    print(json.dumps(assess(a.root, a.prior, a.target), indent=2))
