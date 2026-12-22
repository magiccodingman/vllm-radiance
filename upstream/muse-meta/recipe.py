"""Export an observed vLLM experiment as a read-only JSON launch recipe. Never starts a server."""

import json
import sys
from pathlib import Path


def build(run, lane):
    path = (
        Path(__file__).resolve().parents[2]
        / "benchmarks/results/20261221-muse-meta/receipts.json"
    )
    (item,) = [
        x
        for x in json.loads(path.read_text())
        if x["run"] == "muse-meta-" + run and x["lane"] == lane
    ]
    if "standalone" in item:
        raise ValueError("Use the preserved standalone YAML directly")
    if not item["lane_finished"] or not item["restored"]:
        raise ValueError("Incomplete session")
    fmt = item["source"].split("-")[-2]
    if fmt not in ("NVFP4", "INT4"):
        raise ValueError(fmt)
    pins = json.loads(Path(__file__).with_name("pins.json").read_text())
    (target,) = [p for p in pins if p["id"].endswith("-" + fmt)]
    if not item["source"].endswith(target["sha"][:8]):
        raise ValueError("source mismatch")
    mounts = {
        "/original": item["source"],
        "/model": fmt,
        "/plugin": "upstream/muse-meta/plugin",
        "/bridge": "upstream/muse-meta",
    }
    if any(a.startswith("--speculative-config=") for a in item["args"]):
        mounts["/draft"] = "df-" + fmt
    return dict(
        experimental=True,
        image=item["image"],
        argv=["vllm", "serve", *item["args"]],
        read_only_mounts=mounts,
        env=dict(
            item["env"],
            PYTHONPATH="/bridge:/plugin",
            HF_HUB_OFFLINE="1",
            NCCL_P2P_DISABLE="1",
            OMP_NUM_THREADS="2",
            AITER_JIT_DIR="/jit",
        ),
        writable_cache="/jit",
        probe=item["probe"],
        waves=[[r["size"], r["context"], r["count"]] for r in item["rows"]],
    )


if __name__ == "__main__":
    print(json.dumps(build(*sys.argv[1:]), indent=2))
