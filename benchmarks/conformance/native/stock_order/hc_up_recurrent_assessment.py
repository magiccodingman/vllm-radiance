"""Compare authenticated layer-4 state writes in a single HC-up intervention."""
import argparse
import json
from pathlib import Path

from hc_up_causal_assessment import assess, records
from qwen_r9700_lab.state_producer_trace import compare_tensor_fingerprints


def load_state(root):
    expected = {(rank, rows) for rank in (0, 1) for rows in (1737, 1738)}
    frames = {}
    base = root / "captures"
    for rank, rows in sorted(expected):
        path = base / f"hc-resume-state-rank{rank}-m{rows}.json"
        frame = json.loads(path.read_text())
        if (frame["rank"], frame["packed_rows"]) != (rank, rows) or frame["prefill_lengths"] != [1737]:
            raise ValueError("state receipt lacks packed geometry provenance")
        frames[rank, rows] = frame
    if len(list(base.glob("hc-resume-state-rank*-m*.json"))) != len(expected):
        raise ValueError("unexpected state observer output")
    return frames


def assess_state(stock, candidate, prior, reference, geometry):
    serving = assess(stock, candidate, reference, geometry=geometry)
    old, observed = [{(v['repeat'], v['arm']): v for v in records(path / 'results.jsonl')}
                     for path in (prior, candidate)]
    if old.keys() != observed.keys() or any(old[k]["outputs"] != observed[k]["outputs"] for k in old):
        raise ValueError("state instrumentation changed candidate inference output")
    a, b = load_state(stock), load_state(candidate)
    rows = []
    for (rank, count), left in a.items():
        right = b[rank, count]
        if (left["rank"] != right["rank"] or left["packed_rows"] != right["packed_rows"]
                or any(left[k] != right[k] for k in ("prefill_lengths", "decode_rows", "has_initial"))):
            raise ValueError("state observer saw unmatched scheduling geometry")
        required = {"recurrent_written", "q_non_spec", "k_non_spec", "v_non_spec",
                    "g_non_spec", "beta_non_spec", "prefill_core_output"}
        if count == 1737:
            required.add("convolution_written")
        matched = compare_tensor_fingerprints(left["tensors"], right["tensors"], required=required)
        rows.append(dict(rank=rank, packed_rows=count, intervention=count==geometry,
                         decode_peers=left["decode_rows"], state=matched))
    router = {}
    for rank in (0,1):
        panels = []
        for root in (stock,candidate):
            data = records(root/"captures"/f"resume-layer-rank-{rank}.jsonl")
            panels.append(sorted((r for r in data if r["label"] == "1-device-a-resume"
                                  and r["stage"] == "router-logits"), key=lambda r: r["token_ids_sha256"]))
        if len(panels[0]) != 2 or len(panels[1]) != 2:
            raise ValueError("layer-0 router score coverage changed")
        router[str(rank)] = dict(exact=panels[0] == panels[1], matched_owned_blocks=len(panels[0]))
    return dict(response_checks=serving, matched_prior_candidate=True, state_frames=rows, layer0_router=router)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--geometry", type=int, required=True, choices=(1737,1738))
    args=parser.parse_args()
    print(json.dumps(assess_state(args.stock,args.candidate,args.prior,
                                  json.loads(args.reference.read_text()),args.geometry),indent=2))
