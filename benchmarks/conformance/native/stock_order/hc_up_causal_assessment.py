"""Compare a guarded single-chunk HC-up substitution against capture-only serving."""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def compare_request(stock, candidate):
    a, b = stock["logprobs"], candidate["logprobs"]
    common_history_steps = 0
    for x, y in zip(stock["ids"], candidate["ids"]):
        common_history_steps += 1
        if x != y:
            break
    selected = [abs(x-y) for i,(x,y) in enumerate(zip(a["token_logprobs"],b["token_logprobs"]))
                if i < common_history_steps and stock["ids"][i] == candidate["ids"][i]
                if x is not None and y is not None]
    common = []
    changed_support = []
    for i, (x, y) in enumerate(zip(a["top_logprobs"],b["top_logprobs"])):
        if i >= common_history_steps:
            break
        if x is None or y is None:
            continue
        if x.keys() != y.keys():
            changed_support.append(i)
        common.extend(abs(x[key]-y[key]) for key in x.keys() & y.keys())
    return dict(ids_exact=stock["ids"]==candidate["ids"],text_exact=stock["text"]==candidate["text"],
                finish_exact=stock["finish"]==candidate["finish"],cache_exact=stock["cached"]==candidate["cached"],
                returned_logprobs_exact=a==b,common_history_steps=common_history_steps,selected_max_delta=max(selected,default=None),
                common_top_max_delta=max(common,default=None),top_support_changed_positions=changed_support)


def trace_index(path):
    index = defaultdict(list)
    for row in records(path):
        if row["label"] == "1-device-a-resume":
            key = (row["stage"], row["layer"], row["start"], row["end"], row["token_ids_sha256"])
            index[key].append(row["activation_sha256"])
    return index


def assess(stock, run, expected, *, geometry):
    a,b = [{(v["repeat"],v["arm"]):v for v in records(d/"results.jsonl")} for d in (stock,run)]
    target = (1,"device-a")
    if set(a)!=set(b) or target not in b or len(b)!=4:
        raise ValueError("request panel changed")
    markers = [json.loads(p.read_text()) for p in sorted((run/"captures").glob("canonical-*.json"))]
    if {(v["rank"],v["m"]) for v in markers} != {(0,geometry),(1,geometry)} or len(markers)!=2:
        raise ValueError(f"expected exactly one M{geometry} substitution per rank")
    for marker in markers:
        if marker["mix_sha256"] != expected["devices"]["renderD128"][marker["rank"]]["arms"][geometry - 1737]["expected_output_sha256"]:
            raise ValueError("native canonical output diverged")
    pairs = []
    for key, candidate in b.items():
        control = a[key]
        if control["preemptions"] != candidate["preemptions"] or control["primer_ids"] != candidate["primer_ids"]:
            raise ValueError("primer or preemption control changed")
        clients = [compare_request(x,y) for x,y in zip(control["outputs"],candidate["outputs"],strict=True)]
        if key != target and not all(all(x[k] for k in ("ids_exact","text_exact","finish_exact","cache_exact","returned_logprobs_exact")) for x in clients):
            raise ValueError(f"nonintervention control changed at {key}")
        if not all(x["cache_exact"] for x in clients):
            raise ValueError("intervention cache accounting differs")
        pairs.append(dict(repeat=key[0],arm=key[1],intervention=key==target,
                          stock_peak=control["peak_request_count"],candidate_peak=candidate["peak_request_count"],
                          clients=clients))
    traces = {}
    for rank in (0,1):
        name = f"resume-layer-rank-{rank}.jsonl"
        x,y = [trace_index(d/"captures"/name) for d in (stock,run)]
        matched = x.keys() & y.keys()
        traces[str(rank)] = dict(matched_coordinates=len(matched),stock_only=len(x.keys()-y.keys()),
                                 candidate_only=len(y.keys()-x.keys()),changes=[
                                     dict(stage=k[0],layer=k[1],start=k[2],end=k[3],
                                          stock_events=len(x[k]),candidate_events=len(y[k]))
                                     for k in sorted(matched) if x[k]!=y[k]])
    return dict(markers=markers,pairs=pairs,traces=traces)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock",type=Path)
    parser.add_argument("run",type=Path)
    parser.add_argument("expected",type=Path)
    parser.add_argument("--geometry", type=int, choices=(1737, 1738), default=1737)
    args=parser.parse_args()
    print(json.dumps(assess(args.stock,args.run,json.loads(args.expected.read_text()), geometry=args.geometry),indent=2))
