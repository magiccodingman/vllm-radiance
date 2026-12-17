"""Certify the stock QSA7 projection on a held-out request in three placements."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_successor_stock_holdout import opening, read, trace
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
from replay_qsa3_qkv import checkpoint_qkv, digest


LAYOUTS = ((3, 0, 4), (6, 1, 8), (10, 0, 8))


def capture(observer, rank, step, slot, rows, weight_hash, *, family="qsa7", kind="qkv"):
    packet = read(observer / f"packet-rank-{rank}-step-{step:03}.json")
    start = packet["query_starts"][slot]
    stem = f"heldout-{family}-{kind}-{step:03}-successor-rank-{rank}-m{rows}-start{start}"
    meta = read(observer / f"{stem}.json")
    expected = dict(rank=rank, step=step, rows=rows, focal_start=start,
                    owner=packet["owners"][slot], weight_sha256=weight_hash)
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError("held-out QSA7 capture lost its checkpoint weight or packet identity")
    frame = torch.load(BytesIO(private_bytes(observer / f"{stem}.pt", 256 * 1024)),
                       map_location="cpu", weights_only=True)
    if set(frame) != {"input", "stock"}:
        raise ValueError("unexpected held-out projection fields")
    input_site, stock_site, input_width, output_width = {
        ("block3", "attn-down"): ("attn_hc3.norm", "attn_hc3.down_packed", 8192, 272),
        ("block3", "mlp-down"): ("mlp_hc3.norm", "mlp_hc3.down_packed", 8192, 272),
        ("block3", "qkv"): ("qsa.input", "qsa.raw-qkv", 2048, 4608),
        ("block3", "out"): ("qsa.local-projection-input", "qsa.out_local", 2048, 2048),
        ("qsa7", "qkv"): ("qsa7.input", "qsa7.raw-qkv", 2048, 4608),
        ("qsa7", "out"): ("qsa7.projection-input", "qsa7.out_local", 2048, 2048),
        ("qsa15", "out"): ("qsa15.projection-input", "qsa15.out_local", 2048, 2048),
        ("qsa19", "qkv"): ("qsa19.input", "qsa19.raw-qkv", 2048, 4608),
        ("qsa19", "out"): ("qsa19.projection-input", "qsa19.out_local", 2048, 2048),
        ("qsa23", "qkv"): ("qsa23.input", "qsa23.raw-qkv", 2048, 4608),
        ("qsa23", "out"): ("qsa23.projection-input", "qsa23.out_local", 2048, 2048),
        ("qsa27", "qkv"): ("qsa27.input", "qsa27.raw-qkv", 2048, 4608),
        ("qsa27", "out"): ("qsa27.projection-input", "qsa27.out_local", 2048, 2048),
        ("qsa35", "qkv"): ("qsa35.input", "qsa35.raw-qkv", 2048, 4608),
        ("qsa39", "qkv"): ("qsa39.input", "qsa39.raw-qkv", 2048, 4608),
        ("qsa39", "out"): ("qsa39.projection-input", "qsa39.out_local", 2048, 2048),
        ("qsa35", "out"): ("qsa35.projection-input", "qsa35.out_local", 2048, 2048),
        ("gdn2", "out"): ("gdn.out_input", "gdn.out_local", 2048, 2048),
        ("gdn2", "qkvz"): ("gdn.qkvz_input", "gdn.qkvz_stock", 2048, 6144),
        ("block4", "qkvz"): ("gdn4.qkvz_input", "gdn4.qkvz_raw", 2048, 6144),
        ("block4", "out"): ("gdn4.out_input", "gdn4.out_local", 2048, 2048),
        ("block5", "qkvz"): ("layer5.attention_input", None, 2048, 6144),
        ("block5", "out"): ("gdn5.normalized", "gdn5.out_local", 2048, 2048),
        ("block6", "qkvz"): ("layer6.attention_input", None, 2048, 6144),
        ("block8", "qkvz"): ("layer8.attention_input", None, 2048, 6144),
        ("block6", "out"): ("gdn6.normalized", "gdn6.out_local", 2048, 2048),
        ("gdn8", "qkvz"): ("gdn8.qkvz_input", "gdn8.qkvz_raw", 2048, 6144),
        ("gdn0", "out"): ("gdn0.projection_input", "gdn0.out_local", 2048, 2048),
        ("gdn8", "out"): ("gdn8.projection_input", "gdn8.out_local", 2048, 2048),
        ("gdn9", "qkvz"): ("gdn9.qkvz_input", "gdn9.qkvz_raw", 2048, 6144),
        ("gdn9", "out"): ("gdn9.projection_input", "gdn9.out_local", 2048, 2048),
        ("gdn10", "qkvz"): ("layer10.attention_input", None, 2048, 6144),
        ("gdn10", "out"): ("gdn10.projection_input", "gdn10.out_local", 2048, 2048),
        ("gdn12", "qkvz"): ("layer12.attention_input", "successor.layer12.qkvz_raw", 2048, 6144),
        ("gdn12", "out"): ("gdn12.projection_input", "gdn12.out_local", 2048, 2048),
        ("gdn13", "qkvz"): ("layer13.attention_input", "successor.layer13.qkvz_raw", 2048, 6144),
        ("gdn13", "out"): ("gdn13.projection_input", "gdn13.out_local", 2048, 2048),
        ("gdn14", "qkvz"): ("layer14.attention_input", "successor.layer14.qkvz_raw", 2048, 6144),
        ("gdn14", "out"): ("gdn14.projection_input", "gdn14.out_local", 2048, 2048),
        ("gdn16", "qkvz"): ("successor.layer16.qkvz_input", "successor.layer16.qkvz_raw", 2048, 6144),
        ("gdn16", "out"): ("gdn16.normalized", "gdn16.out_local", 2048, 2048),
        ("gdn17", "qkvz"): ("gdn17.qkvz_input", "gdn17.qkvz_raw", 2048, 6144),
        ("gdn18", "qkvz"): ("gdn18.qkvz_input", "gdn18.qkvz_raw", 2048, 6144),
        ("gdn20", "qkvz"): ("gdn20.qkvz_input", "gdn20.qkvz_raw", 2048, 6144),
        ("gdn21", "qkvz"): ("gdn21.qkvz_input", "gdn21.qkvz_raw", 2048, 6144),
        ("gdn22", "qkvz"): ("layer22.attention_input", None, 2048, 6144),
        ("gdn26", "qkvz"): ("layer26.attention_input", None, 2048, 6144),
        ("gdn26", "out"): ("gdn26.normalized", "gdn26.out_local", 2048, 2048),
        ("gdn28", "qkvz"): ("layer28.attention_input", None, 2048, 6144),
        ("gdn28", "out"): ("gdn28.normalized", "gdn28.out_local", 2048, 2048),
        ("gdn29", "qkvz"): ("layer29.attention_input", None, 2048, 6144),
        ("gdn29", "out"): ("gdn29.normalized", "gdn29.out_local", 2048, 2048),
        ("gdn30", "qkvz"): ("layer30.attention_input", None, 2048, 6144),
        ("gdn30", "out"): ("gdn30.normalized", "gdn30.out_local", 2048, 2048),
        ("gdn32", "qkvz"): ("frontier32.attention_input", None, 2048, 6144),
        ("gdn32", "out"): ("gdn32.normalized", "gdn32.out_local", 2048, 2048),
        ("gdn33", "qkvz"): ("layer33.attention_input", None, 2048, 6144),
        ("gdn33", "out"): ("gdn33.normalized", "gdn33.out_local", 2048, 2048),
        ("hc26", "down"): ("layer26.attn_hc_norm", "layer26.attn_hc_down_packed", 8192, 272),
        ("mlp1", "gate-up"): ("mlp1.gate-up.input", "mlp1.gate-up.output", 2048, 512),
        ("mlp1", "down"): ("mlp1.down.input", "mlp1.down.output", 256, 2048),
        ("mlp1", "gate"): ("mlp1.gate.input", "mlp1.gate.output", 2048, 1),
        ("mlp6", "gate-up"): ("mlp6.gate-up.input", "mlp6.gate-up.output", 2048, 512),
        ("mlp6", "down"): ("mlp6.down.input", "mlp6.down.output", 256, 2048),
        ("mlp6", "gate"): ("mlp6.gate.input", "mlp6.gate.output", 2048, 1),
        ("mlp30", "gate-up"): ("mlp30.gate-up.input", "mlp30.gate-up.output", 2048, 512),
        ("mlp30", "down"): ("mlp30.down.input", "mlp30.down.output", 256, 2048),
        ("mlp30", "gate"): ("mlp30.gate.input", "mlp30.gate.output", 2048, 1),
        ("attn-hc1", "down"): ("attn_hc1.norm", "attn_hc1.down_packed", 8192, 272),
        ("attn-hc1", "up"): ("attn_hc1.silu", "attn_hc1.up", 256, 8192),
        ("ple1", "kv"): ("ple1.embedding", "ple1.packed_kv", 2048, 10240),
        ("hc0-mlp", "down"): ("successor.layer0.mlp.norm", "successor.layer0.mlp.down_packed", 8192, 272),
        ("hc8", "down"): ("mlp_hc8.norm", "mlp_hc8.down_packed", 8192, 272),
        ("hc12", "down"): ("mlp_hc12.norm", "mlp_hc12.down_packed", 8192, 272),
        ("hc8", "up"): ("mlp_hc8.silu", "mlp_hc8.up", 256, 8192),
        ("hc20", "down"): ("mlp_hc20.norm", "mlp_hc20.down_packed", 8192, 272),
        ("hc20", "up"): ("mlp_hc20.silu", "mlp_hc20.up", 256, 8192),
        ("hc21", "down"): ("hc_tail.21.input", "hc_tail.21.down_packed", 8192, 272),
        ("hc27", "down"): ("hc_tail.27.input", "hc_tail.27.down_packed", 8192, 272),
        ("hc31", "down"): ("hc_tail.31.input", "hc_tail.31.down_packed", 8192, 272),
        ("moe20", "gate-up"): ("mlp20.gate-up.input", "mlp20.gate-up.output", 2048, 512),
        ("moe20", "down"): ("mlp20.down.input", "mlp20.down.output", 256, 2048),
        ("moe20", "gate"): ("mlp20.gate.input", "mlp20.gate.output", 2048, 1),
        ("moe21", "gate-up"): ("mlp21.shared_gate_up_input", "mlp21.shared_gate_up_stock", 2048, 512),
        ("mlp_hc22", "down"): ("mlp_hc22.norm", "mlp_hc22.down_packed", 8192, 272),
        ("mlp_hc22", "up"): ("mlp_hc22.silu", "mlp_hc22.up", 256, 8192),
        ("moe22", "gate-up"): ("mlp22.gate-up.input", "mlp22.gate-up.output", 2048, 512),
        ("moe22", "down"): ("mlp22.down.input", "mlp22.down.output", 256, 2048),
        ("moe22", "gate"): ("mlp22.gate.input", "mlp22.gate.output", 2048, 1),
        ("gdn37", "qkvz"): ("frontier37.attention_input", None, 2048, 6144),
        ("gdn38", "qkvz"): ("frontier38.attention_input", None, 2048, 6144),
        ("gdn38", "out"): ("gdn38.normalized", "gdn38.out_local", 2048, 2048),
    }[family, kind]
    for field, width, site in (("input", input_width, input_site), ("stock", output_width, stock_site)):
        value = frame[field]
        if value.shape != (4, width) or value.dtype != torch.bfloat16 or digest(value) != meta[f"{field}_sha256"]:
            raise ValueError(f"held-out {family} {kind} {field} failed shape or payload authentication")
        if site is not None and read(observer / f"heldout-{site}-rank-{rank}-step-{step:03}.json") != dict(
                rank=rank, step=step, slot=slot, site=site, sha256=[digest(row) for row in value]):
            raise ValueError(f"held-out {site} differs from its independent boundary receipt")
    if family in ("gdn10", "gdn22", "gdn26", "gdn28", "gdn29", "gdn30", "gdn32", "gdn33", "gdn37", "gdn38") and kind == "qkvz":
        raw_site = "successor.layer10.qkvz_raw"
        raw_path = observer / f"heldout-{raw_site}-rank-{rank}-step-{step:03}.json"
        if family == "gdn10" and raw_path.is_file():
            slices = ((raw_site, frame["stock"]),)
        else:
            slices = ((f"{family}.qkv", frame["stock"][:, :4096]), (f"{family}.z", frame["stock"][:, 4096:]))
        for site, value in slices:
            if read(observer / f"heldout-{site}-rank-{rank}-step-{step:03}.json") != dict(
                    rank=rank, step=step, slot=slot, site=site, sha256=[digest(row) for row in value]):
                raise ValueError(f"{family} packed stock output differs from its {site} boundary")
    return opening(packet, slot), frame


def boundaries(observer, rank, step, slot):
    sites = {}
    for prefix in ("qsa7.", "layer7.", "successor.layer7.", "exit.06.", "exit.07."):
        for path in observer.glob(f"heldout-{prefix}*-rank-{rank}-step-{step:03}.json"):
            receipt = read(path)
            site = path.name.removeprefix("heldout-").split("-rank-")[0]
            if receipt["site"] != site:
                raise ValueError("held-out boundary receipt does not match its filename")
            if (receipt["rank"], receipt["step"], receipt["slot"], len(receipt["sha256"])) != (
                rank, step, slot, 4
            ):
                raise ValueError(f"invalid held-out boundary at {site}")
            sites[site] = receipt["sha256"]
    required = {"exit.06.block", "exit.06.residual", "exit.06.injection", "layer7.attention_input",
                "qsa7.input", "qsa7.raw-qkv", "qsa7.attention-result", "qsa7.projection-output",
                "layer7.attention_result", "layer7.mlp_input", "exit.07.block"}
    if not required <= sites.keys():
        raise ValueError(f"missing block-7 boundaries {sorted(required - sites.keys())}")
    return sites


def assess(root, stock, earlier, checkpoint):
    report = trace(root, stock)
    if report["focused_event_trace"] != trace(earlier, stock)["focused_event_trace"]:
        raise ValueError("projection capture changed the held-out decoder or verifier result")
    observer = root / "panel-1/observer"
    output = {}
    for rank in (0, 1):
        weight = checkpoint_qkv(checkpoint, rank, layer=7)
        weight_hash = digest(weight)
        old_identity, solo = capture(observer, rank, *LAYOUTS[0], weight_hash)
        controls = {}
        solo_sites = boundaries(observer, rank, 3, 0)
        for step, slot, rows in LAYOUTS[1:]:
            identity, mixed = capture(observer, rank, step, slot, rows, weight_hash)
            if identity != old_identity:
                raise ValueError("held-out QSA7 comparison changed verifier input")
            matches = torch.all(solo["input"].view(torch.uint16)
                                == mixed["input"].view(torch.uint16), dim=1).tolist()
            differences = []
            for index, matches_input in enumerate(matches):
                a, b = (frame["stock"][index].view(torch.uint16).numpy() for frame in (solo, mixed))
                row = dict(position=45 + index, equal_input=matches_input,
                           stock_differences=int(np.count_nonzero(a != b)))
                if matches_input:
                    x = solo["input"][index:index + 1].view(torch.uint16).numpy()
                    tiles = list(certified_tiles(x, weight.view(torch.uint16).numpy()))
                    exact = np.concatenate([words for _, words, _ in tiles])[0]
                    row.update(exact_vs_solo=int(np.count_nonzero(exact != a)),
                               exact_vs_mixed=int(np.count_nonzero(exact != b)))
                differences.append(row)
            mixed_sites = boundaries(observer, rank, step, slot)
            if mixed_sites.keys() != solo_sites.keys():
                raise ValueError("mixed block-7 boundary coverage changed")
            changed = {
                site: [45 + row for row, (a, b) in enumerate(zip(hashes, mixed_sites[site], strict=True)) if a != b]
                for site, hashes in solo_sites.items()
                if hashes != mixed_sites[site]
            }
            controls[slot] = dict(qkv_rows=differences, differing_boundaries=changed)
        output[rank] = dict(weight_sha256=weight_hash, placements=controls)
    return dict(qsa7=output, restored_stream=report["restored_stream"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "stock", "earlier", "checkpoint"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(assess(args.root, args.stock, args.earlier, args.checkpoint), indent=2))
