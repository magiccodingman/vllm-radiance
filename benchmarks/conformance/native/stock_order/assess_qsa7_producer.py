"""Trace the altered layer-7 compressed keys back to their raw projections."""
import argparse
import json
from pathlib import Path
import stat

import torch

from assess_qsa7_cutoff import assess as assess_cutoff, read_frame
from assess_qsa_cutoff_key_only import rows
from assess_qsa_peer_placement import PLACEMENTS, verify_probe
from assess_qsa_producer_scores import digest
from qsa7_producer_capture import GROUPS
from qwen_r9700_lab.linear_policy_evidence import round_fp64_to_bf16


def authenticate(run, trace, rank):
    path = run / "target/captures" / f"qsa7-projection-{trace['owner']}-rank{rank}.pt"
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or not 0 < info.st_size <= 1024**2:
        raise ValueError("invalid private QSA projection capture")
    frame = torch.load(path, map_location="cpu", weights_only=True)
    if (tuple(trace["groups"]) != GROUPS
            or {k: digest(v) for k, v in frame.items()} != trace["hashes"]):
        raise ValueError("QSA projection operands failed authentication")
    return frame


def assess(run, prior_cutoff, prior_producer, prior_span):
    verify_probe(run, prior_cutoff)
    if assess_cutoff(run, prior_producer, prior_span) != assess_cutoff(prior_cutoff, prior_producer, prior_span):
        raise ValueError("projection probe changed the frozen layer-7 cutoff")
    result = {}
    for rank in (0, 1):
        projection = rows(run, f"captures/qsa7-projection-rank{rank}.jsonl")
        cutoff = rows(run, f"captures/qsa7-cutoff-rank{rank}.jsonl")
        waves = rows(run, "held-width3.json")
        if len(projection) != len(cutoff) or len(waves) != len(PLACEMENTS):
            raise ValueError("incomplete projection placement panel")
        frames = {}
        for placement, wave in zip(PLACEMENTS, waves, strict=True):
            if wave["label"] != placement:
                raise ValueError("unexpected projection placement order")
            focal, = [item for item in wave["outputs"] if item["case"] == "timestamp"]
            witness, = [item for item in projection if item["owner"] == focal["owner"]]
            selector, = [item for item in cutoff if item["owner"] == focal["owner"]]
            if any(witness[k] != selector[k] for k in ("size", "mode", "logical", "positions")):
                raise ValueError("projection and cache scopes differ")
            frame = authenticate(run, witness, rank)
            _, compressed, _ = read_frame(run, rank, selector)
            hidden, raw, weight = [frame[k] for k in ("inputs", "raw_k", "weight")]
            ref = round_fp64_to_bf16(hidden.double() @ weight.double().T)
            frames[placement] = hidden, raw, weight, ref, compressed
        base_h, base_k, base_w, base_ref, base_cache = frames["baseline"]
        outcomes = result[str(rank)] = {}
        for placement, (hidden, raw, weight, ref, cache) in frames.items():
            if digest(weight) != digest(base_w):
                raise ValueError("layer-7 projection checkpoint changed")
            groups = outcomes[placement] = {}
            for index, block in enumerate(GROUPS):
                g = slice(index*4, index*4+4)
                raw0, raw1 = base_k[g], raw[g]
                ref0, ref1 = base_ref[g], ref[g]
                groups[str(block)] = dict(
                    hidden_changed_rows=sum(digest(a) != digest(b) for a, b in zip(base_h[g], hidden[g], strict=True)),
                    raw_changed_words=int((raw0.view(torch.int16) != raw1.view(torch.int16)).sum()),
                    reference_changed_words=int((ref0.view(torch.int16) != ref1.view(torch.int16)).sum()),
                    baseline_raw_vs_reference_words=int((raw0.view(torch.int16) != ref0.view(torch.int16)).sum()),
                    raw_vs_reference_words=int((raw1.view(torch.int16) != ref1.view(torch.int16)).sum()),
                    fp64_mean_changed_words=int((raw0.double().mean(0) != raw1.double().mean(0)).sum()),
                    cached_key_exact=digest(base_cache[block]) == digest(cache[block]),
                )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "prior_cutoff", "prior_producer", "prior_span"):
        parser.add_argument(arg, type=Path)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2, allow_nan=False))
