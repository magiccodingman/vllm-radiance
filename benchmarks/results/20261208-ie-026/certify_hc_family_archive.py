"""Recover full independent focal references from the preserved two-rank HC-up screen."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource

import numpy as np

from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
from audit_hc_up_sparse_consensus import operand_weight
from replay_qwen4_attention_hc_up import frames


ARCHIVE_SHA256 = "8929e21ee9343d5fa5d01aea5e627cf2154f5dfbe4beb57f8338177a66b0612d"


def read_archive(path, site):
    if path.stat().st_size > 1 << 20:
        raise ValueError("oversized archived screen")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("unknown hardware screen provenance")
    content = raw.decode().strip()
    records = []
    while content:
        record, end = json.JSONDecoder().raw_decode(content)
        if record["site"] == site:
            records.append(record)
        content = content[end:].strip()
    if [x["rank"] for x in records] != [0, 1]:
        raise ValueError("expected archived evidence on both ranks")
    return records


def family_reference(capture, model, archive, site):
    records = read_archive(archive, site)
    key, weight = operand_weight(model, site, records[0]["weight_sha256"])
    lhs = stock = historical = None
    sampled = {}
    ranks = []
    for rank, record in enumerate(records):
        plans = {p["rows"]: p for p in record["full_intervention_plan"]}
        if set(plans) != {2164, 2292} or record["weight_sha256"] != records[0]["weight_sha256"]:
            raise ValueError("missing geometry or rank-local weight disagreement")
        frozen = frames(capture / "observations", rank, site)
        gpus = record["partitioned_exact_screen"]
        if not gpus["matched_focal_output_exact"] or not gpus["exact_sample_and_invariance_passed"]:
            raise ValueError("GPU archive has incomplete cross-placement fidelity")
        seen = {}
        for rows, start, packed, captured_stock in frozen:
            if rows not in plans:
                continue
            plan = plans[rows]
            if ((start, plan["span"]) != (plan["start"], 2164)
                    or sha256(packed).hexdigest() != plan["input_sha256"]):
                raise ValueError("captured input has wrong placement or digest")
            focal = np.frombuffer(packed, "<u2").reshape(rows, 256)[start:start+2164]
            partial = np.frombuffer(captured_stock, "<u2").reshape(128, 8192)
            if lhs is None:
                lhs = focal.copy()
                stock = partial.copy()
                consensus = np.ones(partial.shape, dtype=bool)
                historical = plan["expected_gate_sha256"]
            if not np.array_equal(focal, lhs) or plan["expected_gate_sha256"] != historical:
                raise ValueError("cross-rank or cross-geometry focal history disagreement")
            consensus &= stock == partial
            seen[rows] = seen.get(rows, 0) + 1
            for row, col, _, exact in plan["updates"]:
                if sampled.setdefault((row, col), exact) != exact:
                    raise ValueError("previous adjudications conflict")
        comparisons = gpus["comparisons"]
        if (seen.keys() != {2164, 2292} or [o["rows"] for o in comparisons] != [2164, 2292]
                or any(not o["permutation_equal"] or o["exact_word_mismatches"]
                       or o["held_out_mismatches"] for o in comparisons)):
            raise ValueError("insufficient matching GPU geometry, permutation or sampled result")
        ranks.append({"rank": rank, "admitted_waves": seen, "archived_screen": comparisons})

    held_out = {(i * 31, (i * 127 + 17) % 8192) for i in range(64)} - sampled.keys()
    for row, col in held_out:
        sampled[row,col] = exact_dot_bf16(lhs[row].tolist(), weight[col].tolist())
    if any(o["checked_words"] != len(sampled) or o["held_out_words"] != len(held_out)
           for rank in ranks for o in rank["archived_screen"]):
        raise ValueError("reconstructed coordinates differ from archived screen")

    digest = sha256()
    checks = fallback = total_disagreements = consensus_disagreements = 0
    falsifiers = []
    for offset, words, repairs in certified_tiles(lhs, weight):
        digest.update(words.tobytes())
        fallback += repairs
        for (row,col), expected in sampled.items():
            if offset <= row < offset + len(words):
                if int(words[row-offset,col]) != expected:
                    raise ValueError("dense reference differs from a prior adjudicated word")
                checks += 1
        if offset >= len(stock):
            continue
        stop = min(offset + len(words), len(stock))
        differs = words[:stop-offset] != stock[offset:stop]
        total_disagreements += int(differs.sum())
        wrong_consensus = differs & consensus[offset:stop]
        consensus_disagreements += int(wrong_consensus.sum())
        for relative, col in np.argwhere(wrong_consensus)[:8-len(falsifiers)].tolist():
            row = offset + relative
            expected = exact_dot_bf16(lhs[row].tolist(), weight[col].tolist())
            if expected != int(words[relative,col]) or (row,col) in sampled:
                raise ValueError("integer falsifier failed independent or held-out check")
            falsifiers.append({"row":row, "column":col, "equal_stock_word":int(stock[row,col]),
                               "exact_integer_word":expected})
    if checks != len(sampled):
        raise ValueError("archived numerical coverage incomplete")
    return {"site":site, "checkpoint_key":key, "capture":capture.name, "screen":archive.parent.name,
            "screen_sha256":ARCHIVE_SHA256, "ranks":ranks, "weight_sha256":records[0]["weight_sha256"],
            "focal_input_sha256":sha256(lhs.tobytes()).hexdigest(), "focal_shape":[2164,8192],
            "dense_output_sha256":digest.hexdigest(), "historical_sparse_sha256":historical,
            "dense_equals_historical":digest.hexdigest()==historical, "integer_fallbacks":fallback,
            "archived_gpu_exact_coordinates_checked":checks, "dense_vs_gpu_digest":"unavailable in archived screen",
            "first_128_rows_vs_solo_stock_differences":total_disagreements,
            "first_128_rows_stock_consensus_differences":consensus_disagreements,
            "held_out_stock_consensus_integer_falsifiers":falsifiers,
            "threads":len(list(Path("/proc/self/task").iterdir())),
            "address_space_limit_bytes":resource.getrlimit(resource.RLIMIT_AS)[0],
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture","model","archive"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--site", choices=("layer1-mlp","layer2-mlp","layer2-attention"), required=True)
    args=parser.parse_args()
    print(json.dumps(family_reference(args.capture,args.model,args.archive,args.site), indent=2))
