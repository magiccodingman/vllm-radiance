"""Certify the two candidate writer projections without changing live outputs."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

import torch

from assess_grouped_hc_down_exact import private_bytes
from assess_heldout_blocks9_to12 import assess
from assess_heldout_dictionary_ple_candidate import assessed_placements
from assess_verifier_successor_qsa3_reference import out_weight
from assess_verifier_successor_shared3_reference import checkpoint_weight as shared_weight
from assess_successor_stock_holdout import read
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from replay_qkvz_family import checkpoint_weight, sha
from replay_qsa3_qkv import checkpoint_qkv


DESCRIPTORS = (
    (5, "writer-gdn5", "qkvz", 6144, "layer5.attention_input", "gdn5.qkv", "gdn5.z"),
    (7, "writer-qsa7", "qkv", 4608, "qsa7.input", "qsa7.raw-qkv", None),
)

STATE_WRITER_DESCRIPTORS = tuple(
    (layer, f"writer-gdn{layer}", "qkvz", 6144, f"layer{layer}.attention_input", None, None)
    for layer in (6, 8, 9)
)


def boundary(observer, rank, step, slot, site):
    item = read(observer / f"writer-frontier-{site}-rank-{rank}-step-{step:03}.json")
    if ((item["rank"], item["step"], item["slot"], item["site"], item["positions"])
            != (rank, step, slot, site, [44, 45]) or len(item["sha256"]) != 2):
        raise ValueError(f"invalid writer boundary {site}")
    return item["sha256"]


def grade(root, prior, checkpoint, *, plan_dir=None):
    torch.set_num_threads(2)
    frozen = assess(root, prior, lineage=True, producer=True, writer_frontier=True)
    observer = root / "panel-1/observer"
    placements, _ = assessed_placements(observer)
    results = grade_projections(observer, placements, checkpoint, DESCRIPTORS, plan_dir=plan_dir)
    return dict(ranks=results, frozen_raw_logits_exact=frozen["frozen_raw_logits_exact"],
                observer_off_exact=frozen["observer_off_exact"], restored_stream=frozen["restored_stream"])


def grade_projections(observer, placements, checkpoint, descriptors, *, plan_dir=None, native_replacements=None):
    torch.set_num_threads(2)
    results = {}
    for rank in (0, 1):
        sites = {}
        for layer, family, kind, width, input_site, stock_site, tail_site in descriptors:
            if kind == "qkvz":
                weight = checkpoint_weight(checkpoint, rank, layer)
            elif kind == "out":
                projection = "self_attn.o_proj" if family.startswith("writer-qsa") else "linear_attn.out_proj"
                weight = out_weight(checkpoint, rank, layer=layer, projection=projection)
            elif kind == "gate-up":
                weight = shared_weight(checkpoint, rank, kind, layer=layer)
            else:
                weight = checkpoint_qkv(checkpoint, rank, layer=layer)
            weight_hash = sha(weight)
            checked, baseline_input, baseline_stock = {}, None, None
            arms, packets = [], []
            for step, slot, rows in placements:
                writer_step = step - 1
                writer = read(observer / f"packet-rank-{rank}-step-{writer_step:03}.json")
                reader = read(observer / f"packet-rank-{rank}-step-{step:03}.json")
                writer_slot = writer["owners"].index(reader["owners"][slot])
                start = writer["query_starts"][writer_slot]
                writer_rows = writer["real_rows"]
                packets.append({key: writer[key] for key in (
                    "graph_mode", "query_starts", "positions", "input_hmac", "proposal_hmac", "seed_hmac")})
                name = f"heldout-{family}-{kind}-{writer_step:03}-successor-rank-{rank}-m{writer_rows}-start{start}"
                meta = read(observer / f"{name}.json")
                expected = dict(rank=rank, step=writer_step, rows=writer_rows, focal_start=start,
                                owner=writer["owners"][writer_slot], weight_sha256=weight_hash)
                if (writer["positions"][start:start + 4] != [44, 45, 46, 47]
                        or any(meta[key] != value for key, value in expected.items())):
                    raise ValueError("writer projection lost its owner, geometry or checkpoint shard")
                frame = torch.load(BytesIO(private_bytes(observer / f"{name}.pt", 40 * 1024)),
                                   map_location="cpu", weights_only=True)
                if set(frame) != {"input", "stock"}:
                    raise ValueError("unexpected writer capture fields")
                inputs, stock = frame["input"], frame["stock"]
                if (inputs.shape != (2, 2048) or stock.shape != (2, width)
                        or inputs.dtype != torch.bfloat16 or stock.dtype != torch.bfloat16
                        or any(sha(frame[key]) != meta[f"{key}_sha256"] for key in frame)
                        or (input_site is not None and [sha(row) for row in inputs] != boundary(
                            observer, rank, writer_step, writer_slot, input_site))):
                    raise ValueError("writer projection inputs failed authentication")
                main = stock if tail_site is None else stock[:, :4096]
                if stock_site is not None and [sha(row) for row in main] != boundary(
                        observer, rank, writer_step, writer_slot, stock_site):
                    raise ValueError("stock packed projection failed its native boundary")
                if tail_site is not None and [sha(row) for row in stock[:, 4096:]] != boundary(
                        observer, rank, writer_step, writer_slot, tail_site):
                    raise ValueError("stock Z did not match its native boundary")
                writer_path = observer / f"dictionary-gdn{layer}-conv-writer-rank-{rank}-step-{writer_step:03}.json"
                native_writer_link = None
                if kind == "qkvz" and writer_path.is_file():
                    source = read(writer_path)
                    expected_packed = [sha(row[:4096]) for row in stock]
                    replacement = (native_replacements or {}).get((family, rank))
                    if replacement is not None:
                        manifest = read(replacement.with_suffix(".manifest"))
                        raw = private_bytes(replacement.with_suffix(".raw"), 2 * width * 2)
                        app = read(observer / f"{family}-apply-rank-{rank}-step-{writer_step:03}.json")
                        positions = manifest["positions"]
                        if (not app["peers_exact"] or app["positions"] != positions
                                or app["canonical_sha256"] != sha256(raw).hexdigest()
                                or app["canonical_sha256"] != manifest["canonical_sha256"]
                                or len(raw) != len(positions) * width * 2):
                            raise ValueError("retained writer replacement failed native linkage")
                        for index, position in enumerate(positions):
                            start = index * width * 2
                            expected_packed[position - 44] = sha256(raw[start:start + 8192]).hexdigest()
                    native_writer_link = expected_packed == source["packed"]
                    if not native_writer_link:
                        raise ValueError("packed writer capture was not the native convolution operand")
                if input_site is None and native_writer_link is not True:
                    raise ValueError("writer without a separate input tap requires native packed-output authentication")
                if baseline_input is None:
                    baseline_input, baseline_stock = inputs, stock
                canonical_rows = []
                for row in inputs:
                    digest = sha(row)
                    if digest not in checked:
                        exact, _ = certify_tiled_fp64_bf16_projection(row.unsqueeze(0), weight)
                        checked[digest] = exact[0]
                    canonical_rows.append(checked[digest])
                canonical = torch.stack(canonical_rows)
                arms.append(dict(
                    step=writer_step, slot=writer_slot, rows=writer_rows, native_writer_link=native_writer_link,
                    input_exact_to_solo=[sha(a) == sha(b) for a, b in zip(inputs, baseline_input, strict=True)],
                    stock_words_from_solo=(stock.view(torch.int16) != baseline_stock.view(torch.int16)).sum(1).tolist(),
                    stock_words_from_canonical=(stock.view(torch.int16) != canonical.view(torch.int16)).sum(1).tolist(),
                    input_sha256=[sha(row) for row in inputs], stock_sha256=[sha(row) for row in stock],
                    canonical_sha256=[sha(row) for row in canonical],
                ))
            if (arms[0]["rows"], arms[-1]["rows"]) != (4, 4) or arms[0]["stock_sha256"] != arms[-1]["stock_sha256"]:
                raise ValueError("writer projection repeat solo differs")
            positions = [index for index in range(2)
                         if len({arm["input_sha256"][index] for arm in arms}) == 1
                         and len({arm["stock_sha256"][index] for arm in arms}) > 1]
            sites[family] = dict(weight_sha256=weight_hash, distinct_certified_words=len(checked) * width,
                                 positions_eligible_for_causal_replay=[44 + i for i in positions], arms=arms)
            if plan_dir is not None and positions:
                write_plan(plan_dir, family, rank, width, weight_hash, arms, positions, checked, packets)
        results[rank] = sites
    return results


def write_plan(root, family, rank, width, weight_hash, arms, positions, checked, packets):
    payload = b"".join(checked[arms[0]["input_sha256"][i]].view(torch.uint8).numpy().tobytes() for i in positions)
    selected = [44 + index for index in positions]
    manifest = dict(rank=rank, family=family, width=width, positions=selected, weight_sha256=weight_hash,
                    canonical_sha256=sha256(payload).hexdigest(),
                    arms=[{key: arm[key] for key in ("step", "slot", "rows", "input_sha256", "stock_sha256")}
                          for arm in arms])
    manifest["writer_packets"] = packets
    root.mkdir(mode=0o700, exist_ok=True)
    for extension, data in (("raw", payload), ("manifest", json.dumps(manifest, sort_keys=True).encode())):
        path = root / f"{family}-rank{rank}.{extension}"
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            stream.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--plan-dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(grade(args.root, args.prior, args.checkpoint, plan_dir=args.plan_dir), indent=2))
