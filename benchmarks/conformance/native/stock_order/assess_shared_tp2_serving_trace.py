import hashlib
import json
import sys
from pathlib import Path
import torch

from qsa_exact_operation_panel import digest
from qsa_fresh_witness import first_pair_boundary
from shared_tp2_serving_trace import family_weights
from qwen_r9700_lab.invariance_screen import assess_target_fidelity
from qwen_r9700_lab.natural_telemetry import emitted_target_observations, require_emitted_coverage
from qwen_r9700_lab.linear_policy_evidence import certify_fp64_bf16_projection
from tp1_projection_screen import read_projection_weight

target, stock, model = Path("/target"), Path("/stock"), Path("/model")
labels = ("focal-first", "focal-last")
include_target_fidelity = "--target-fidelity" in sys.argv[1:]
flags = [flag for flag in sys.argv[1:] if flag != "--target-fidelity"]
if flags not in ([], ["--candidate"], ["--early-census"], ["--layer0-candidate"], ["--family-candidate"]):
    raise SystemExit("expected --candidate, --early-census --layer0-candidate or --family-candidate")
family = flags == ["--family-candidate"]
candidate = flags in (["--candidate"], ["--layer0-candidate"], ["--family-candidate"])
early = flags in (["--early-census"], ["--layer0-candidate"], ["--family-candidate"])
layer = 0 if flags in (["--layer0-candidate"], ["--family-candidate"]) else 18
marker = target / f"captures/shared-tp2-layer{layer}-canonical.json"
contracts = json.loads(marker.read_text()) if candidate else {}
raw_comparisons = {}

streams = ("gdn-natural-head-rank0", "gdn-natural-head-rank1", "gdn-natural-logits-rank0")
def raw(root, owner, stream, reply):
    rows = [x for x in map(json.loads, (root/"evidence"/f"{stream}.jsonl").read_text().splitlines())
            if x["owner"] == owner]
    require_emitted_coverage(dict(usage=reply["usage"], tokens=reply["choice"]["token_ids"]), rows)
    if [x["position"] for x in rows] != list(range(127,135)):
        raise ValueError("incomplete raw emitted coverage")
    return [{k:v for k,v in x.items() if k!="owner"} for x in rows]
def compare(left_root, left, right_root, right):
    result = dict(usage_exact=left["usage"] == right["usage"],
                  wire={name: left["choice"][name] == right["choice"][name]
                        for name in ("token_ids", "text", "logprobs", "finish_reason")}, raw={})
    for stream in streams:
        a, b = raw(left_root, left["owner"], stream, left), raw(right_root, right["owner"], stream, right)
        result["raw"][stream] = [x["position"] for x, y in zip(a,b,strict=True) if x != y]
    return result


replies = {label:{lane:json.loads((root/f"{label}-wire.json").read_text())
                  for lane,root in (("stock",stock),("active",target))} for label in labels}
for label, lanes in replies.items():
    raw_comparisons[label] = {}
    for name in ("focal","peer"):
        result = compare(stock, lanes["stock"][name], target, lanes["active"][name])
        if not candidate and (not result["usage_exact"] or not all(result["wire"].values())
                              or any(result["raw"].values())):
            raise ValueError("TP2 observer changed visible or raw output")
        raw_comparisons[label][name] = result
cross_order = {lane:{name:compare(root, replies[labels[0]][lane][name],
                                root, replies[labels[1]][lane][name])
                     for name in ("focal","peer")}
               for lane,root in (("stock",stock),("active",target))}

index=json.loads((model/"model.safetensors.index.json").read_text())["weight_map"]
prefix=f"model.language_model.layers.{layer}.mlp"
down=read_projection_weight(model,index,prefix+".shared_expert.down_proj.weight")
gate=read_projection_weight(model,index,prefix+".shared_expert_gate.weight")
results={}
for label in labels:
    per_rank=[]
    all_tensors=[]
    for rank in (0,1):
        suffix = "" if layer == 18 else f"-layer{layer}"
        stem=f"shared-tp2-{label}-rank{rank}{suffix}"
        raw_frames=list(map(json.loads,(target/"captures"/f"{stem}.jsonl").read_text().splitlines()))
        traces={row["stage"]:row for row in raw_frames}
        expected_stages={"gate-input","down-input","down-stock","gate-stock","shared-before-reduce",
                         "routed-before-combine","shared-after-reduce","local-combined","final"}
        if len(raw_frames)!=len(traces) or set(traces)!=expected_stages:
            raise ValueError("incomplete or duplicate TP2 reduction traces")
        tensors,hashes={},{}
        for stage in ("gate-input","down-input","down-stock","gate-stock","local-combined","final"):
            path=target/"captures"/f"{stem}-{stage}.pt"
            if path.stat().st_mode & 0o077 or path.stat().st_size>2*1024**2:
                raise ValueError("unexpected private tensor size or mode")
            hashes[stage]=hashlib.sha256(path.read_bytes()).hexdigest()
            tensor=torch.load(path,weights_only=True,map_location="cpu")
            if digest(tensor)!=traces[stage]["digest"]:
                raise ValueError("captured tensor drift")
            tensors[stage]=tensor
        errors={}
        for name,weight in (("down",down.split(256,dim=1)[rank].contiguous()),("gate",gate)):
            expected,proof=certify_fp64_bf16_projection(tensors[name+"-input"],weight)
            if proof["failed_coordinates"]:
                raise ValueError("uncertified live rank-local reference")
            errors[name]=dict(weight_sha256=digest(weight),reference_sha256=digest(expected),
                              stock_words_different=int((expected.view(torch.int16)!=tensors[name+"-stock"].view(torch.int16)).sum()))
        if candidate:
            control = contracts[label][str(rank)]
            applied = json.loads((target/"captures"/f"{stem}-intervention.json").read_text())
            if applied != dict(label=label, rank=rank, checked=control):
                raise ValueError("missing or altered TP2 intervention receipt")
            baseline = {row["stage"]:row for row in
                        map(json.loads,(stock/"captures"/f"{stem}.jsonl").read_text().splitlines())}
            for stage in ("gate-input","down-input","down-stock","gate-stock","routed-before-combine"):
                if traces[stage] != baseline[stage]:
                    raise ValueError(f"TP2 intervention changed the sealed {stage} control")
            if traces["local-combined"]["digest"] == baseline["local-combined"]["digest"]:
                raise ValueError("TP2 substitution did not change the local composition")
        per_rank.append(dict(rank=rank,traces=traces,fixture_hashes=hashes,reference=errors))
        all_tensors.append(tensors)
    branch=[row["traces"]["local-combined"] for row in per_rank]
    flags=[(row["routed_reduced"],row["skip_final"],row["sequence_parallel"]) for row in branch]
    if flags[0]!=flags[1] or flags[0][1:]!=(False,False):
        raise ValueError("unsupported live TP2 reduction branch")
    if flags[0][0]:
        if any(digest(a["final"])!=digest(a["local-combined"]) for a in all_tensors):
            raise ValueError("separate reduction expected no final sum")
        composition="shared-reduced-separately"
    else:
        expected=all_tensors[0]["local-combined"]+all_tensors[1]["local-combined"]
        if any(digest(a["final"])!=digest(expected) for a in all_tensors):
            raise ValueError("fused TP2 result differs from independent sum")
        composition="combined-local-shared-and-routed-before-final-reduction"
    results[label]=dict(composition=composition,ranks=per_rank)
earliest = {}
if early:
    for rank in (0, 1):
        boundary = first_pair_boundary(target, rank=rank)
        layers = {}
        for layer in (0, 1):
            frame_sets = []
            for label in labels:
                stem = f"shared-tp2-{label}-rank{rank}-layer{layer}"
                frames = [json.loads(line) for line in
                          (target / "captures" / f"{stem}.jsonl").read_text().splitlines()]
                if len(frames) != len(expected_stages) or {row["stage"] for row in frames} != expected_stages:
                    raise ValueError("incomplete early rank-local MoE trace")
                frame_sets.append(frames)
            comparison = []
            for a, b in zip(*frame_sets, strict=True):
                if (a["stage"], a["shape"]) != (b["stage"], b["shape"]):
                    raise ValueError("early rank-local MoE trace order changed")
                comparison.append(dict(stage=a["stage"], focal_exact=a["spans"][0] == b["spans"][1],
                                       peer_exact=a["spans"][1] == b["spans"][0]))
            layers[layer] = comparison
        earliest[rank] = dict(boundaries=boundary["boundaries"], first=boundary["first_differences"],
                              early_moe=layers)
family_evidence = {}
if family:
    weights = family_weights(target / "captures")
    if not weights:
        raise ValueError("missing checkpoint family manifest")
    for label in labels:
        family_evidence[label] = {}
        for rank in (0, 1):
            per_layer = {}
            for site in range(40):
                suffix = "" if site == 18 else f"-layer{site}"
                path = target / "captures" / f"shared-tp2-{label}-rank{rank}{suffix}-intervention.json"
                evidence = json.loads(path.read_text())
                seen = evidence["checked"]
                if (evidence["label"] != label or evidence["rank"] != rank
                        or seen["weight_sha256"] != weights[str(rank)][str(site)]
                        or set(seen) != {"input_sha256", "stock_sha256", "weight_sha256", "reference_sha256"}):
                    raise ValueError("incomplete live TP2 family receipt")
                per_layer[site] = seen
            family_evidence[label][rank] = per_layer
report = dict(observer_fidelity=not candidate, causal_candidate=candidate,
              raw_streams=streams, layer=layer, orders=results,
              same_order=raw_comparisons, cross_order=cross_order, earliest=earliest,
              family_evidence=family_evidence)
if include_target_fidelity:
    prompts = [json.loads((root.parent / "prompts.json").read_text()) for root in (stock, target)]
    if (prompts[0] != prompts[1] or set(prompts[0]) != {"focal", "peer"}
            or any(len(prompt) != 128 for prompt in prompts[0].values())):
        raise ValueError("TP2 shared-expert target audit requires matching sealed prompts")
    report["target_fidelity"] = {}
    for stream in streams:
        observations = {}
        for lane, root in (("stock", stock), ("active", target)):
            rows = []
            for order, lanes in replies.items():
                for name, reply in lanes[lane].items():
                    response = dict(usage=reply["usage"], tokens=reply["choice"]["token_ids"])
                    rows.extend(emitted_target_observations(
                        f"{order}:{name}", stream, prompts[0][name], response,
                        raw(root, reply["owner"], stream, reply)))
            observations[lane] = rows
        left = observations["stock"]
        report["target_fidelity"][stream] = assess_target_fidelity(
            [(entry.case, entry.surface) for entry in left], left, observations["active"])
print(json.dumps(report, indent=2))
