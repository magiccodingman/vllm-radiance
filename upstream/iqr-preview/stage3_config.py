"""Produce a research-only variant of the validated IE-027 service."""
import json
from pathlib import Path


def configure(service, root, models, preview):
    def mount(source, target):
        path = Path(source).resolve(strict=True)
        service["volumes"].append({
            "type": "bind", "source": str(path), "target": target,
            "read_only": True, "bind": {"create_host_path": False},
        })

    assert service["mem_limit"] == service["memswap_limit"] == "38654705664"
    assert [d["source"] for d in service["devices"]] == [
        "/dev/kfd", "/dev/dri/renderD128", "/dev/dri/renderD129"
    ]
    model, = (v for v in service["volumes"] if v["target"] == "/model")
    model["source"] = str((root / "config").resolve(strict=True))
    mount(models / "IQ5R-55a15845", "/models-iqr")
    mount(preview, "/preview")
    mount(root / "routed3.so", "/routed.so")
    mount(root / "bridge.so", "/oracle.so")
    mount(root / "tp1/transport.so", "/transport.so")
    mount(root / "sdbuild", "/build")
    service["entrypoint"] = ["python", "/preview/api_worker.py"]
    service["environment"].update(
        IQR_RAD_DIR="/models-iqr", IQR_TRANSPORT="lane4", IQR_WIDE="1",
        RADIANCE_QUARK_MXFP4_MOE="0",
    )
    args = service["command"]
    if args[0] != "/model":
        raise ValueError("unexpected reference model path")
    # The Python API entrypoint does not normalize the serve positional argument.
    args[0] = "--model=/model"
    for i, arg in enumerate(args):
        key, _, value = arg.partition("=")
        if key == "--compilation-config":
            args[i] = key + "=" + json.dumps({
                "mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [4, 8],
            })
        if key == "--speculative-config":
            spec = json.loads(value)
            del spec["quantization"]
            spec["draft_load_config"] = {"load_format": "safetensors"}
            args[i] = key + "=" + json.dumps(spec)
    args.extend([
        "--load-format=iq5r_preview", "--attention-backend=TRITON_ATTN",
        "--dtype=bfloat16",
        '--hf-overrides={"text_config":{"ple_embedding_dtype":"float8_e4m3fn"}}',
    ])
