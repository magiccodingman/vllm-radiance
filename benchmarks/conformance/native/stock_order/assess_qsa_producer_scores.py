"""Adjudicate the held-out QSA cutoff from authenticated private score operands."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import stat

import torch

from assess_qsa_holdout_row_causality import observed, single_wire
from assess_qsa_producer_row import CASE, row_capture
from qwen_r9700_lab.qsa_score_reference import qsa_fp64_scores, qsa_fsum_score


def digest(value):
    return sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def read_arm(run, prior, rank):
    _, selection, trace = row_capture(run, prior, rank)
    path = run / "target/captures" / f"qsa-producer-operands-rank{rank}.pt"
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or not 0 < info.st_size <= 2 * 1024**2:
        raise ValueError("private QSA reference frame failed its custody or size bound")
    frame = torch.load(path, map_location="cpu", weights_only=True)
    key_bytes, q, scores = (frame[k] for k in ("key_bytes", "query", "scores"))
    dtype = getattr(torch, frame["key_dtype"].removeprefix("torch."))
    keys = key_bytes.view(dtype)
    if (frame["position"], frame["length"], len(keys)) != (12095, 12304, trace["visible"]):
        raise ValueError(f"{CASE} frame geometry differs from its frozen trace")
    if (digest(q) != trace["query_sha256"]
            or [digest(row) for row in key_bytes] != trace["key_groups"]
            or [digest(row.reshape(1)) for row in scores] != trace["score_groups"]):
        raise ValueError("private score operands differ from their runtime fingerprints")
    return q, keys, scores.tolist(), selection


def rank_scores(scores):
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("nonfinite visible score")
    return sorted(range(len(scores)), key=lambda index: (-scores[index], index))


def assess(stock, canonical, prior_stock, prior_canonical):
    if (observed(stock) != observed(prior_stock) or observed(canonical) != observed(prior_canonical)
            or single_wire(stock) != single_wire(canonical)):
        raise ValueError("score capture perturbed the frozen verifier or greedy wire")
    results = {}
    pair = (463, 2858)
    for rank in (0, 1):
        q0, k0, n0, s0 = read_arm(stock, prior_stock, rank)
        q1, k1, n1, s1 = read_arm(canonical, prior_canonical, rank)
        if digest(q0) != digest(q1):
            raise ValueError("selector reference requires identical captured queries")
        arms = results[str(rank)] = {}
        for name, q, keys, native, selected in (("stock", q0, k0, n0, s0), ("canonical", q1, k1, n1, s1)):
            values = qsa_fp64_scores(q, keys).tolist()
            ranking = rank_scores(values)
            selected_blocks = {token // 4 for token in selected}
            count = len(selected_blocks)
            if count != 512 or selected_blocks != set(rank_scores(native)[:count]):
                raise ValueError("native score ranking fails to reproduce the selected block membership")
            direct = [qsa_fsum_score(q.double().tolist(), keys[i].double().tolist()) for i in pair]
            if any(not math.isclose(x, values[i], rel_tol=0, abs_tol=1e-12)
                   for x, i in zip(direct, pair, strict=True)):
                raise ValueError("independent scalar and matrix references disagree at the cutoff")
            arms[name] = dict(native_pair=[native[i] for i in pair], fp64_pair=direct,
                              native_margin=native[pair[1]]-native[pair[0]],
                              fp64_margin=direct[1]-direct[0],
                              fp64_boundary=ranking[count-1:count+1],
                              fp64_membership_exact=selected_blocks == set(ranking[:count]),
                              native_only=sorted(selected_blocks-set(ranking[:count])),
                              fp64_reference_only=sorted(set(ranking[:count])-selected_blocks),
                              max_native_abs_error=max(abs(a-b) for a,b in zip(values,native,strict=True)))
    return dict(block_pair=pair, ranks=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "canonical", "prior_stock", "prior_canonical"):
        parser.add_argument(name, type=Path)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2, allow_nan=False))
