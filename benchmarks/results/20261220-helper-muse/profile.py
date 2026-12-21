"""Render a single Muse Glimmer model in StillDeadcode Radiance 2.11."""
import json
import sys

IMAGE = "stilldeadcode/radiance@sha256:b56da29bb34220667a785a6f0c576ab4ba8d5a371dfea884c1f62b3f79502c51"
PINS = {
    4: ("b2cc2604d3030ede81749d50f21e8d001f5c7340",
        "ab4b0d5df3a23d80851ef94325d73519c2d259b972a2940c7cf20bf5e6fb5a09"),
    8: ("dc1fe61cf34d65a9d997602ff489d0d9d219d5a1",
        "1dcb04ba0680497be7d375e76ef7cd98fe1340496ced504318a0522866307c48"),
}


def render(tp=2, width=15, slots=8, budget=2048, context=262144,
           kv="i8", wire="exact", headroom=768, window="default",
           patches=16384, tower="auto", short_from=0, interleave=None,
           tip=False):
    if tp not in (1, 2) or width not in (0, 1, 3, 7, 15) or slots < 1:
        raise ValueError("invalid geometry")
    model = {
        "model": "/models/muse.rad", "tp": tp, "tp-wire": wire,
        "max-model-len": context, "max-num-seqs": slots,
        "max-num-batched-tokens": budget, "kv-cache-dtype": kv,
        "num-speculative-tokens": width, "prefix-cache-mib": 4096,
        "checkpoint-slots": 32, "mm-max-patches": patches,
        "temp": 1.0, "top-p": 0.95, "top-k": 64,
        "reasoning-effort-map": {"max": "xhigh"}, "default-max-tokens": 16384,
        "max-tokens-cap": 16384,
    }
    if short_from:
        if width <= 3 or not 2 <= short_from <= slots or window == "adaptive":
            raise ValueError("invalid short block threshold")
        model["draft-short-from"] = short_from
    if interleave is not None:
        model["prefill-interleave"] = interleave
    if tip:
        model["checkpoint-policy"] = "tip-only"
    if tower not in ("auto","ram","vram") or patches < 0 or (not patches and tower!="auto"):
        raise ValueError("invalid media configuration")
    if tower != "auto":
        model["vision-tower-placement"] = tower
    if window != "default":
        model["draft-window"] = window
    lines = ["server:", "  host: 0.0.0.0", "  port: 8000", "memory:",
             f"  gpu-headroom-mib: {headroom}", "models:", "  muse15:"]
    for key, value in model.items():
        lines.append(f"    {key}: {json.dumps(value)}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(**json.loads(sys.argv[1] if len(sys.argv) > 1 else "{}")), end="")
