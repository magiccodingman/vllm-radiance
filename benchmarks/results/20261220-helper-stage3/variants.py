"""Apply bounded TP2 trials to a service from stage3_config.configure."""
import json
from pathlib import Path


def experiment(service, scratch, variant):
    """Return the exact GDN block and the independent wave specifications."""
    flags = service["environment"]
    if flags["RADIANCE_USE_R4D_AR_QUANT"] != "0" or flags["NCCL_P2P_DISABLE"] != "1":
        raise ValueError("keep the experimental transport controls")
    args = service["command"]
    if "--tensor-parallel-size=2" not in args or "--load-format=iq5r_preview" not in args:
        raise ValueError("requires the TP2 IQ5R adapter")

    def bind(path, dest, writable=False):
        service["volumes"].append(dict(type="bind", source=str(path.resolve(strict=True)),
                                       target=dest, read_only=not writable))

    flags.update(RADIANCE_USE_R4D_AR="1", IQR_TP2_PACK_CACHE="/packs")
    bind(scratch / "packs", "/packs", writable=True)
    slots, mib, block, width = 24, 10240, 2176, 3
    waves = ["8192,24,512"]
    if variant in ("ram", "ram-static", "ram-kv"):
        bind(Path("benchmarks/results/20261220-helper-stage2e/plan.json"), "/tier/plan.json")
        flags["IQR_HOST_ROWS"] = "2048"
        if variant != "ram-static":
            flags["IQR_MIGRATE"] = "on"
        if variant == "ram-kv":
            mib += 1792
            waves += ["32768,16,512"]
    elif variant == "hc":
        for name in ("hyperconnection.py", "ops/hc_rdna4.py"):
            rel = Path("vllm/models/qwen4_exp/amd") / name
            bind(scratch / "hc3" / rel, "/opt/vllm/lib/python3.12/site-packages/" + str(rel))
    elif variant == "draft7":
        width, block = 7, 2304
        args.append("--block-size=2304")
    elif variant == "draft-fp8":
        pass
    elif variant == "no-draft":
        width, block = 0, 2112
    elif variant == "gdn":
        flags.update(VLLM_GDN_DECODE_KERNEL="cuda", VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE="1")
    elif variant == "long":
        waves = ["262144,1,512", "262144,4,1024"]
    elif variant == "wide":
        mib = 11776
        waves += ["32768,16,512", "65536,8,512", "128000,8,1024"]
    elif variant != "control":
        raise ValueError(variant)

    updates = {
        "--max-num-seqs": slots, "--max-model-len": 262144,
        "--kv-cache-memory-bytes": mib * 1024**2,
        "--custom-histogram-buckets": {"iteration_tokens": [block * 2 - 1, 6144]},
    }
    output = []
    for arg in args:
        key, _, value = arg.partition("=")
        if key == "--speculative-config":
            if not width:
                continue
            spec = json.loads(value)
            spec["num_speculative_tokens"] = width
            if variant == "draft-fp8":
                spec["quantization"] = "fp8"
            arg = key + "=" + json.dumps(spec)
        elif key == "--compilation-config":
            cfg = json.loads(value)
            cfg["cudagraph_capture_sizes"] = [(width + 1) * n for n in (1, 2, 4, 8, 12, 16, 20, 24)]
            arg = key + "=" + json.dumps(cfg)
        elif key in updates:
            arg = key + "=" + json.dumps(updates.pop(key), separators=(",", ":"))
        output.append(arg)
    if updates:
        raise ValueError(f"missing controls: {list(updates)}")
    service["command"] = output
    return block, waves


def independent_pair(service):
    """Split admission across two workers. Keep one global host cap and lock."""
    entry = Path(__file__).resolve().with_name("pair_launch.py")
    service["volumes"].append(dict(type="bind", source=str(entry), target="/pair_launch.py",
                                   read_only=True))
    service["entrypoint"] = ["python", "-S", "/pair_launch.py"]
    first, = service["ports"]
    if first["host_ip"] != "127.0.0.1" or first["published"] != "18746":
        raise ValueError("unexpected loopback port")
    service["ports"].append(dict(first, target=8001, published="18747"))
    env = service["environment"]
    if env["ROCR_VISIBLE_DEVICES"] != "0,1":
        raise ValueError("unexpected GPU assignment")
    env["RADIANCE_USE_R4D_AR"] = "0"
    env.pop("IQR_TP2_PACK_CACHE")
    args = service["command"]
    for i, arg in enumerate(args):
        key, _, value = arg.partition("=")
        if key == "--speculative-config":
            spec = json.loads(value)
            spec["draft_tensor_parallel_size"] = 1
            args[i] = key + "=" + json.dumps(spec)
        elif key == "--compilation-config":
            cfg = json.loads(value)
            cfg["cudagraph_capture_sizes"] = [4, 8, 16, 32]
            args[i] = key + "=" + json.dumps(cfg)
        elif key == "--custom-histogram-buckets":
            args[i] = key + '={"iteration_tokens":[4351,4608]}'
        else:
            args[i] = {
                "--tensor-parallel-size=2": "--tensor-parallel-size=1",
                "--max-num-batched-tokens=6144": "--max-num-batched-tokens=4608",
                "--kv-cache-memory-bytes=10737418240": "--kv-cache-memory-bytes=3221225472",
                "--max-num-seqs=24": "--max-num-seqs=8",
                "--max-model-len=262144": "--max-model-len=131072",
            }.get(arg, arg)
