"""Run a checkpoint-backed routed expert witness without starting a model server."""
import argparse
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from assess_moe_site import bf16, load
from assess_native_route import PREFIX, read_packed, reference
from check_quark_mxfp4_moe_native import (
    MoEActivation, aiter_triton_kernel_w4a16_moe_forward, check_placement,
    prepare_native_experts,
)


def captured_reduction(x, scores, forward, rank, root, *, replay_shared=False):
    """Compare real RCCL reduction against host BF16 sums of both local results."""
    import torch.distributed as dist

    from qsa_exact_operation_panel import digest
    from verifier_projection_panel import capture_projection_graph

    focal = len(x)//2
    shared = torch.zeros_like(x)
    historical = []
    for local_rank in (0, 1):
        _, receipt = load(root, "solo-family-trace", local_rank, "native-route")
        routed = torch.from_numpy(bf16(receipt["output"]).copy()).reshape(-1)
        if replay_shared:
            _, combination = load(root, "solo-family-trace", local_rank, "precombine")
            if not np.array_equal(combination["routed"].reshape(-1),receipt["output"].reshape(-1)):
                raise ValueError("historical combination has a different routed contribution")
            shared_row = torch.from_numpy(bf16(combination["shared"]).copy()).reshape(-1)
            routed = (routed + shared_row).bfloat16().float()
            if local_rank == rank:
                shared[focal].copy_(shared_row)
        historical.append(routed)
    historical_sum = (historical[0] + historical[1]).bfloat16().cuda()

    local = forward(x, scores)
    if replay_shared:
        local = local + shared
    collected = [torch.empty_like(local) for _ in range(2)]
    dist.all_gather(collected, local)
    host = [tensor.cpu().float() for tensor in collected]
    expected = (host[0] + host[1]).bfloat16().cuda()
    static_shared = shared.clone()

    def reduce(value):
        output = forward(value, scores)
        if replay_shared:
            output = output + static_shared
        dist.all_reduce(output)
        return output

    def diff(left, right):
        return int((left.contiguous().view(torch.int16) != right.contiguous().view(torch.int16)).sum())

    eager = reduce(x)
    outcome = dict(rank=rank, rows=len(x), replay_shared=replay_shared, eager_words=diff(eager, expected),
                   historical_focal_words=diff(eager[focal],historical_sum),
                   eager_sha256=digest(eager), historical_focal_sha256=digest(historical_sum))
    graph, static, output = capture_projection_graph(x.clone(), reduce, None)
    graph.replay()
    outcome["initial_words"] = diff(output, expected)
    static.copy_(x.flip(0))
    static_shared.copy_(shared.flip(0))
    graph.replay()
    outcome["changed_words"] = diff(output, expected.flip(0))
    static.copy_(x)
    static_shared.copy_(shared)
    graph.replay()
    outcome["restored_words"] = diff(output, expected)
    torch.cuda.synchronize()
    dist.barrier()
    graph.reset()
    dist.barrier()
    return outcome


def assess(root, model, prior, rank, *, frozen_gammas=False, collective=False, checkpoint_router=False):
    expected_devices = 2 if collective else 1
    if (torch.cuda.device_count() != expected_devices
            or not torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.startswith("gfx1201")):
        raise ValueError("unexpected physical gfx1201 device assignment")
    recorded, values = load(root, "solo-family-trace", rank, "native-route")
    evidence = json.loads(prior.read_text())["ranks"][str(rank)]
    if recorded != evidence["receipts"][0] or recorded["applies_weights_on_input"]:
        raise ValueError("unexpected retained native route")
    index_bytes = (model / "model.safetensors.index.json").read_bytes()
    index = json.loads(index_bytes)["weight_map"]
    expected, scales_hashes = reference(model, index, values, rank)
    if {str(k):v for k,v in scales_hashes.items()} != evidence["checkpoint_scale_sha256"]:
        raise ValueError("selected checkpoint expert scale hashes changed")
    ids = values["ids"].reshape(-1)
    if len(ids) != 8 or len(set(ids.tolist())) != 8:
        raise ValueError("expected eight observed experts")
    gamma = values["gammas"].reshape(-1)
    if gamma.dtype == np.dtype("<u2"):
        gamma = bf16(gamma)
    if not np.isfinite(gamma).all() or (gamma <= 0).any():
        raise ValueError("invalid retained expert probabilities")
    expert_count = 256
    branch = (rank * 256, (rank + 1) * 256)
    start, stop = branch
    weights = [torch.zeros((expert_count, 512, 1024), dtype=torch.uint8, device="cuda"),
               torch.zeros((expert_count, 2048, 128), dtype=torch.uint8, device="cuda")]
    scales = [torch.full((expert_count,512,64),127,dtype=torch.uint8,device="cuda"),
              torch.full((expert_count,2048,8),127,dtype=torch.uint8,device="cuda")]
    populated = range(expert_count) if checkpoint_router else ids.tolist()
    for expert in populated:
        for projection, group, part in (("gate_proj",0,slice(0,256)),("up_proj",0,slice(256,512)),
                                        ("down_proj",1,slice(None))):
            for field, target in (("weight",weights),("weight_scale",scales)):
                tensor=read_packed(model,index,f"{PREFIX}.{expert}.{projection}.{field}")
                divisor=2 if field=="weight" else 32
                selected=tensor[start:stop] if group==0 else tensor[:,start//divisor:stop//divisor]
                target[group][expert,part].copy_(torch.from_numpy(np.array(selected,copy=True)))
    w1,w2,config=prepare_native_experts(weights,scales)
    x0=torch.from_numpy(bf16(values["x"]).copy()).cuda().bfloat16().reshape(1,2048)
    scores=torch.full((1,expert_count),-1000.,dtype=torch.float32,device="cuda")
    scores[0,ids.tolist()]=torch.tensor(np.log(gamma),device="cuda",dtype=torch.float32)
    if set(scores.topk(8).indices[0].tolist()) != set(ids.tolist()):
        raise ValueError("reconstructed router selected different experts")

    def forward(x, router):
        return aiter_triton_kernel_w4a16_moe_forward(
            x, w1, w2, router, 8, True, activation=MoEActivation.SILU,
            quant_config=config, global_num_experts=expert_count,
        )

    def run(*, reduce=False):
        solo=forward(x0,scores)
        observed=torch.from_numpy(bf16(values["output"]).copy()).reshape_as(solo)
        accuracy=float(np.linalg.norm(solo.float().cpu().numpy().reshape(-1)-expected)/np.linalg.norm(expected))
        reports=[]
        torch.manual_seed(6887)
        for width in (8,64,256):
            peers=torch.randn(width,2048,device="cuda",dtype=torch.bfloat16)*0.25
            peers[width//2].copy_(x0[0])
            router=scores.expand(width,-1).contiguous()
            packed=forward(peers,router)
            reports.append(dict(rows=width, check=check_placement(peers,router,forward,packed),
                                focal_matches_session_solo=torch.equal(packed[width//2],solo[0])))
        result=dict(relative_error=accuracy, focal_words_vs_historical=int((solo.float().cpu()!=observed).sum()),
                    cases=reports)
        if reduce:
            result["collective"]=captured_reduction(peers,router,forward,rank,root)
        return result

    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import weight_mx_scale
    def hash_tensor(tensor):
        return sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

    packed_tensors = dict(w1=w1.storage.data, w2=w2.storage.data,
                          s1=weight_mx_scale(config.w1_precision).storage.data,
                          s2=weight_mx_scale(config.w2_precision).storage.data)
    packed_exact = {name: all(hash_tensor(tensor[expert]) ==
                                 recorded["packing"][name]["selected_expert_sha256"][str(expert)]
                                 for expert in ids.tolist()) for name,tensor in packed_tensors.items()}
    result=dict(rank=rank,index_sha256=sha256(index_bytes).hexdigest(),experts=ids.tolist(),
                packed_exact=packed_exact, reconstructed=run())
    if frozen_gammas:
        from aiter.ops.triton.moe.moe_routing import routing as module

        native_routing = module.routing
        gamma_table = torch.zeros(expert_count, dtype=torch.bfloat16, device="cuda")
        gamma_table[ids.tolist()] = torch.tensor(gamma, dtype=torch.bfloat16, device="cuda")
        observations = []

        def replay_routing(*args, **kwargs):
            routing, gather, scatter = native_routing(*args, **kwargs)
            topk = routing.topk_ids.flatten().long()
            indices = scatter.flatten().long()
            if len(topk) != len(indices) or len(topk) != len(routing.gate_scal):
                raise ValueError("unexpected routed replay layout")
            desired = gamma_table[topk]
            injected = torch.empty_like(routing.gate_scal, dtype=torch.bfloat16)
            injected.scatter_(0, indices, desired)
            if len(topk) == 8 and not torch.cuda.is_current_stream_capturing():
                if not torch.equal(gather.flatten().long()[indices], torch.arange(8,device="cuda")):
                    raise ValueError("routing maps do not invert for the focal row")
                observed_ids = topk.tolist()
                if set(observed_ids) != set(ids.tolist()) or hash_tensor(desired) != hash_tensor(injected[indices]):
                    raise ValueError("captured route weights were not reproduced")
                observations.append(dict(ids=observed_ids, injected_bf16_sha256=hash_tensor(injected[indices])))
            routing.gate_scal = injected
            return routing, gather, scatter

        with patch.object(module, "routing", replay_routing):
            result["frozen_gammas"] = run(reduce=collective)
        if not observations:
            raise ValueError("did not observe frozen focal routing")
        result["frozen_gamma_observation"] = observations[0]
    if checkpoint_router:
        from aiter.ops.triton.moe.moe_routing import routing as module
        from tp1_projection_screen import read_projection_weight
        from vllm.model_executor.determinism.batch_invariant import (
            _resolve_block_sizes, mm_dtype_batch_invariant,
        )

        _resolve_block_sizes()
        router_weight = read_projection_weight(model,index,"model.language_model.layers.7.mlp.gate.weight").cuda()
        if router_weight.shape != (expert_count,2048) or router_weight.dtype != torch.bfloat16:
            raise ValueError("unexpected checkpoint router weight")
        native_routing = module.routing
        observed_routes = []

        def route_only(*args, **kwargs):
            routing, gather, scatter = native_routing(*args, **kwargs)
            topk = routing.topk_ids
            if topk.shape == (1,8) and not torch.cuda.is_current_stream_capturing():
                indices = scatter.flatten().long()
                observed_routes.append(dict(ids=topk[0].tolist(),
                                            gamma_dtype=str(routing.gate_scal.dtype),
                                            gamma_sha256=hash_tensor(routing.gate_scal[indices])))
            return routing, gather, scatter

        def project_router(rows):
            return mm_dtype_batch_invariant(rows, router_weight.t(), torch.bfloat16)

        def from_router(rows, _):
            return forward(rows,project_router(rows))

        with patch.object(module, "routing", route_only):
            actual=from_router(x0,None)
            cases=[]
            torch.manual_seed(6887)
            for width in (8,64,256):
                rows=torch.randn(width,2048,device="cuda",dtype=torch.bfloat16)*0.25
                rows[width//2].copy_(x0[0])
                logits=project_router(rows)
                outputs=from_router(rows,None)
                cases.append(dict(rows=width,check=check_placement(rows,logits,from_router,outputs),
                                  router_selected_experts=int(logits.topk(8).indices.unique().numel()),
                                  focal_exact=torch.equal(outputs[width//2],actual[0])))
            if collective:
                dynamic_reductions = {
                    "routed": captured_reduction(rows,logits,from_router,rank,root),
                    "combined": captured_reduction(rows,logits,from_router,rank,root,replay_shared=True),
                }
        observed=torch.from_numpy(bf16(values["output"]).copy()).reshape_as(actual)
        result["checkpoint_router"]=dict(
            weight_sha256=hash_tensor(router_weight), observed=observed_routes[0],
            loaded_experts=len(populated),
            focal_words_vs_historical=int((actual.float().cpu()!=observed).sum()),
            cases=cases,
        )
        if collective:
            result["checkpoint_router"]["dynamic_collectives"] = dynamic_reductions
    return result


def run_collective_rank(rank, capture, model, previous, output, checkpoint_router):
    import torch.distributed as dist

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=(output / "rendezvous").as_uri(),
                            world_size=2, rank=rank, timeout=timedelta(seconds=45),
                            device_id=torch.device("cuda", rank))
    try:
        result=assess(capture,model,previous,rank,frozen_gammas=not checkpoint_router,
                      collective=True,checkpoint_router=checkpoint_router)
        with (output/f"rank{rank}.json").open("x") as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture",type=Path)
    parser.add_argument("model",type=Path)
    parser.add_argument("previous",type=Path)
    parser.add_argument("rank",type=int,choices=(0,1),nargs="?")
    parser.add_argument("--collective-output",type=Path)
    parser.add_argument("--frozen-gammas", action="store_true")
    parser.add_argument("--checkpoint-router", action="store_true")
    args=parser.parse_args()
    if args.collective_output is not None:
        if args.rank is not None or not args.collective_output.is_absolute():
            parser.error("collective output requires an absolute scratch path and no fixed rank")
        torch.multiprocessing.spawn(run_collective_rank,
                                    args=(args.capture,args.model,args.previous,args.collective_output,
                                          args.checkpoint_router),nprocs=2)
    elif args.rank is not None:
        print(json.dumps(assess(args.capture,args.model,args.previous,args.rank,
                                frozen_gammas=args.frozen_gammas,checkpoint_router=args.checkpoint_router),indent=2,allow_nan=False))
    else:
        parser.error("provide a rank or --collective-output")
