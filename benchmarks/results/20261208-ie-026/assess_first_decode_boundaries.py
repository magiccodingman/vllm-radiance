"""Grade two first-decode traces against previously measured forced logits."""

import argparse
import json
from pathlib import Path


def grade(frozen, observed, boundaries, *, heads=None, prior=None):
    decoder_sites = ["embedding", *(f"exit.{layer:02d}" for layer in range(40))]
    sites = decoder_sites + (["final.multistream", "final.sample"] if heads is not None else [])
    if (heads is None) != (prior is None):
        raise ValueError("Head tracing requires the previous frozen decoder receipts")
    modes = ("mtp0", "mtp")
    if set(frozen) != set(observed) or set(observed) != set(boundaries) or set(boundaries) != set(modes):
        raise ValueError("Expected the admitted zero-draft and three-draft MTP arms")
    rank_results = []
    for mode, width in zip(modes, (1, 4), strict=True):
        if observed[mode] != frozen[mode]:
            raise ValueError(f"{mode} trace changed the frozen unmasked logits")
        if set(boundaries[mode]) != {0, 1}:
            raise ValueError(f"{mode} trace did not produce both physical TP rank receipts")
        first_decode = observed[mode]["rows"][1]
        for rank, record in boundaries[mode].items():
            if (
                record["rank"] != rank
                or record["history_sha256"] != observed[mode]["history_sha256"]
                or record["position"] != first_decode["position"]
                or record["index"] != 0
                or record["native_rows"] != width
                or first_decode["native_rows_for_request"] != width
                or set(record["boundaries"]) != set(sites)
            ):
                raise ValueError(f"{mode} rank {rank} trace identity or coverage changed")
    if heads is not None:
        if set(heads) != set(modes):
            raise ValueError("Head tracing requires both comparison arms")
        for mode in modes:
            if set(heads[mode]) != {0, 1}:
                raise ValueError(f"{mode} head trace is missing a rank")
            for rank, record in boundaries[mode].items():
                decoder = {site: record["boundaries"][site] for site in decoder_sites}
                if decoder != prior[mode][str(rank)]["boundaries"]:
                    raise ValueError(f"{mode} rank {rank} changed the frozen decoder boundaries")
                head = heads[mode][rank]
                if (
                    {k: v for k, v in record.items() if k != "boundaries"}
                    != {k: v for k, v in head.items() if k != "boundaries"}
                    or set(head["boundaries"]) != {"head.input", "head.local"}
                ):
                    raise ValueError(f"{mode} rank {rank} head lost focal row identity")
        sites += ["head.input", "head.local"]
    for rank in (0, 1):
        left, right = (boundaries[mode][rank]["boundaries"] for mode in modes)
        if heads is not None:
            left = left | heads["mtp0"][rank]["boundaries"]
            right = right | heads["mtp"][rank]["boundaries"]
        differences = []
        for site in sites:
            a, b = left[site], right[site]
            if (a["dtype"], a["shape"]) != (b["dtype"], b["shape"]):
                raise ValueError(f"Rank {rank} focal row layout changed at {site}")
            if a["sha256"] != b["sha256"]:
                differences.append(site)
        rank_results.append(dict(rank=rank, compared=len(sites),
                                 first_difference=differences[0] if differences else None,
                                 differing_sites=differences))
    return dict(history_sha256=observed["mtp"]["history_sha256"],
                position=observed["mtp"]["rows"][1]["position"], ranks=rank_results)


def read(path):
    return json.loads(path.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zero_draft", type=Path, help="Sanitized zero-draft run receipt directory")
    parser.add_argument("three_drafts", type=Path, help="Sanitized three-draft run receipt directory")
    parser.add_argument("--head", action="store_true", help="Include final mixer and local vocabulary output")
    args = parser.parse_args()
    arms = {"mtp0": args.zero_draft, "mtp": args.three_drafts}
    root = Path(__file__).resolve().parent
    frozen = {
        mode: read(root / f"a12-forced-stock-{suffix}-capture.json")["arms"][mode]["capture"]
        for mode, suffix in (("mtp0", "mtp0"), ("mtp", "mode"))
    }
    observed = {mode: read(path / "mode-results.json") for mode, path in arms.items()}
    boundaries = {
        mode: {rank: read(path / f"first-decode-rank-{rank}.json") for rank in (0, 1)}
        for mode, path in arms.items()
    }
    heads = prior = None
    if args.head:
        heads = {
            mode: {rank: read(path / f"first-decode-head-rank-{rank}.json") for rank in (0, 1)}
            for mode, path in arms.items()
        }
        prior = read(root / "a12-first-decode-boundaries.json")["traces"]
    print(json.dumps(grade(frozen, observed, boundaries, heads=heads, prior=prior), indent=2))
