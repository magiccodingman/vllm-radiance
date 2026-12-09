"""Adjudicate both residual layer-11 QSA rows under the coupled K reference."""
import argparse
from collections import Counter
import json
from pathlib import Path
import stat

import torch

from assess_qsa_coupled import by_wave, span_differences
from assess_qsa_cutoff_key_only import rows
from assess_qsa_peer_placement import PLACEMENTS, verify_probe
from assess_qsa_producer_scores import digest, rank_scores
from qwen_r9700_lab.qsa_score_reference import qsa_fp64_scores

POSITIONS = (11479, 11756)


def read_frame(run, owner, rank, report, *, layer=11):
    pos = report["position"]
    path = run / "target/captures" / f"qsa{layer}-residual-{owner}-{pos}-rank{rank}.pt"
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or not 0 < info.st_size <= 2 * 1024**2:
        raise ValueError("invalid private layer-11 residual frame")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if {name: digest(data[name]) for name in ("query", "key_bytes", "scores")} != report["hashes"]:
        raise ValueError("residual selector frame failed authentication")
    dtype = getattr(torch, data["key_dtype"].removeprefix("torch."))
    keys = data["key_bytes"].view(dtype)
    if len(keys) != report["visible"] or len(data["scores"]) != report["visible"]:
        raise ValueError("residual selector coverage is incomplete")
    return data["query"], keys, data["scores"]


def assess(run, prior, *, layer=11, positions=POSITIONS):
    select_site = "qsa-selected" if layer == 11 else f"qsa{layer}-selected"
    verify_probe(run, prior)
    if span_differences(run) != span_differences(prior):
        raise ValueError("residual probe perturbed the known sparse output span")
    result = {}
    for rank in (0, 1):
        for owned_layer in (7, 11):
            live, frozen = [by_wave(arm, rank, "qsa-piecewise-owned-key", owned_layer) for arm in (run, prior)]
            if any({k: v for k, v in live[label].items() if k != "owner"} !=
                   {k: v for k, v in frozen[label].items() if k != "owner"} for label in PLACEMENTS):
                raise ValueError("residual probe perturbed a sealed K intervention")
        traces = rows(run, f"captures/qsa{layer}-residual-rank{rank}.jsonl")
        selectors = rows(run, f"captures/qsa{layer}-residual-selector-rank{rank}.jsonl")
        waves = rows(run, "held-width3.json")
        if len(traces) != 3 or len(selectors) != 3:
            raise ValueError("residual capture did not retain all placements")
        frames = {}
        for label, wave in zip(PLACEMENTS, waves, strict=True):
            if label != wave["label"]:
                raise ValueError("residual wave order changed")
            focal, = [item for item in wave["outputs"] if item["case"] == "timestamp"]
            trace, = [item for item in traces if item["owner"] == focal["owner"]]
            scored, = [item for item in selectors if item["owner"] == focal["owner"]]
            if any(trace[k] != scored[k] for k in ("mode", "size", "logical", "positions")):
                raise ValueError("residual scorer did not use the authenticated owner")
            cells = frames[label] = {}
            for pos in positions:
                report = scored["reports"][str(pos)]
                if report["position"] != pos or report["visible"] != (pos + 1)//4:
                    raise ValueError("illegal residual selector location")
                q, keys, scores = read_frame(run, focal["owner"], rank, report, layer=layer)
                surface = trace["residual"][str(pos)]
                tokens = [i for i in surface[select_site]["selected"] if i >= 0]
                compressed = {i//4 for i in tokens if i < 4*report["visible"]}
                residual = [i for i in tokens if i >= 4*report["visible"]]
                if len(compressed) != 512 or residual != list(range(4*report["visible"], pos+1)):
                    raise ValueError("unexpected compressed/residual selector membership")
                fp64 = qsa_fp64_scores(q, keys).tolist()
                cells[pos] = surface, q, keys, scores, tokens, compressed, fp64, report["backend"]
        panel = result[str(rank)] = {}
        for label in PLACEMENTS[1:]:
            placements = panel[label] = {}
            for pos in positions:
                a, q0, k0, s0, t0, c0, f0, backend0 = frames["baseline"][pos]
                b, q1, k1, s1, t1, c1, f1, backend1 = frames[label][pos]
                if (a.keys() != b.keys() or k0.dtype != k1.dtype or q0.dtype != q1.dtype
                        or q0.shape != q1.shape or k0.shape != k1.shape):
                    raise ValueError("comparison does not match residual descriptors")
                key_changes = (k0.contiguous().view(torch.uint8) !=
                               k1.contiguous().view(torch.uint8)).any(1).sum().item()
                score_changes = (s0.view(torch.int32) != s1.view(torch.int32)).sum().item()
                ranks0, ranks1 = set(rank_scores(f0)[:512]), set(rank_scores(f1)[:512])
                excluded = {prefix + "-" + site for prefix in ("qsa", "qsa7", "qsa15")
                            for site in ("main-slots", "token-to-req")}
                placements[str(pos)] = dict(
                    changed_boundaries=[site for site in a if site not in excluded and a[site] != b[site]],
                    query_exact=digest(q0) == digest(q1), differing_key_blocks=key_changes,
                    differing_native_scores=score_changes, backends=[backend0, backend1],
                    native_selection_order_exact=t0 == t1, native_token_membership_exact=Counter(t0) == Counter(t1),
                    baseline_only_blocks=sorted(c0-c1), comparison_only_blocks=sorted(c1-c0),
                    direct_reference_coverage=[ranks0 == c0, ranks1 == c1],
                    reference_selection_exact=ranks0 == ranks1,
                )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("prior", type=Path)
    print(json.dumps(assess(**vars(parser.parse_args())), indent=2))
