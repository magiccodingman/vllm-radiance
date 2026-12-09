"""Adjudicate layer-7 peer-placement selection on private native operands."""

import argparse
import json
from pathlib import Path
import stat

import torch

from assess_peer_row12146 import assess as assess_producer
from assess_qsa_cutoff_key_only import rows
from assess_qsa_peer_placement import PLACEMENTS, verify_probe
from assess_qsa_producer_scores import digest, rank_scores
from qwen_r9700_lab.qsa_score_reference import qsa_fp64_scores, qsa_fsum_score

BLOCKS = (2935, 638)


def read_frame(run, rank, trace):
    path = run / "target/captures" / f"qsa7-private-{trace['owner']}-rank{rank}.pt"
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or not 0 < info.st_size <= 2 * 1024**2:
        raise ValueError("invalid private layer-7 operand capture")
    frame = torch.load(path, map_location="cpu", weights_only=True)
    q, keys, scores = (frame[k] for k in ("query", "key_bytes", "scores"))
    if ({k: digest(value) for k, value in (("query", q), ("keys", keys), ("scores", scores))}
            != trace["hashes"]):
        raise ValueError("layer-7 operand capture does not match its fingerprint")
    if (frame["position"], frame["length"], len(keys), len(scores)) != (
            12146, 12304, trace["visible"], trace["visible"]):
        raise ValueError("wrong layer-7 selector position or length")
    dtype = getattr(torch, frame["key_dtype"].removeprefix("torch."))
    return q, keys.view(dtype), scores


def assess(run, prior_producer, prior_span):
    verify_probe(run, prior_producer)
    if assess_producer(run, prior_span) != assess_producer(prior_producer, prior_span):
        raise ValueError("cutoff probe perturbed the frozen producer diagnosis")
    result = {}
    for rank in (0, 1):
        cutoff = rows(run, f"captures/qsa7-cutoff-rank{rank}.jsonl")
        producers = rows(run, f"captures/qsa-producer-12146-rank{rank}.jsonl")
        waves = rows(run, "held-width3.json")
        if not len(cutoff) == len(producers) == len(PLACEMENTS):
            raise ValueError("layer-7 cutoff placement panel is incomplete")
        frames = {}
        for placement, wave in zip(PLACEMENTS, waves, strict=True):
            if wave["label"] != placement:
                raise ValueError("layer-7 wave order changed")
            focal, = [item for item in wave["outputs"] if item["case"] == "timestamp"]
            trace, = [item for item in cutoff if item["owner"] == focal["owner"]]
            producer, = [item for item in producers if item["owner"] == focal["owner"]]
            if trace["visible"] != 3036 or trace["backend"] != "triton" or producer["position"] != 12146:
                raise ValueError("unexpected layer-7 row or backend")
            tokens = [i for i in producer["boundaries"]["qsa7-selected"]["selected"] if i >= 0]
            first_residual = 4 * trace["visible"]
            if [i for i in tokens if i >= first_residual] != list(range(first_residual, 12147)):
                raise ValueError("layer-7 residual tokens differ from the logical tail")
            selected = {i // 4 for i in tokens if i < first_residual}
            if len(selected) != 512:
                raise ValueError("compressed selector membership is incomplete")
            q, keys, scores = read_frame(run, rank, trace)
            frames[placement] = q, keys, scores, selected, trace["backend"]

        base_q, base_keys, base_scores, _, _ = frames["baseline"]
        panel = result[str(rank)] = {}
        for placement, (q, keys, scores, selected, backend) in frames.items():
            if digest(q) != digest(base_q) or keys.shape != base_keys.shape or keys.dtype != base_keys.dtype:
                raise ValueError("layer-7 operands lack common query or key geometry")
            reference = qsa_fp64_scores(q, keys).tolist()
            native = scores.tolist()
            direct = [qsa_fsum_score(q.double().tolist(), keys[i].double().tolist()) for i in BLOCKS]
            if any(abs(value-reference[i]) > 1e-12 for value, i in zip(direct, BLOCKS, strict=True)):
                raise ValueError("independent score checks disagree")
            ref_top = rank_scores(reference)[:512]
            native_top = rank_scores(native)[:512]
            if selected != set(native_top):
                raise ValueError("native scores do not reproduce observed layer-7 selection")
            key_changes = (keys.contiguous().view(torch.uint8) !=
                           base_keys.contiguous().view(torch.uint8)).any(dim=1).nonzero().flatten().tolist()
            score_changes = (scores.view(torch.int32) != base_scores.view(torch.int32)).nonzero().flatten().tolist()
            panel[placement] = dict(
                backend=backend, changed_key_blocks=key_changes, changed_score_blocks=score_changes,
                native_pair=[native[i] for i in BLOCKS], fp64_pair=direct,
                native_margin=native[BLOCKS[1]]-native[BLOCKS[0]], fp64_margin=direct[1]-direct[0],
                fp64_membership_exact=set(ref_top) == selected,
                additional_in_reference=sorted(set(ref_top)-selected),
                additional_in_native=sorted(selected-set(ref_top)),
                max_native_abs_error=max(abs(a-b) for a,b in zip(native, reference, strict=True)),
            )
    return dict(block_pair=BLOCKS, ranks=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("prior_producer", type=Path)
    parser.add_argument("prior_span", type=Path)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2, allow_nan=False))
