"""Measure serialized prefix retention under distinct host KV writes."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def post(server, route, body):
    request = Request(server + route, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def parse_metrics(text):
    wanted = {
        "stores": "kv_offload_store_bytes",
        "loads": "kv_offload_load_bytes",
        "external_hits": "external_prefix_cache_hits",
        "preemptions": "num_preemptions",
    }
    return {
        key: sum(map(float, re.findall(rf'^vllm:{name}_total\{{[^}}]*\}}\s+(\S+)', text, re.MULTILINE)))
        for key, name in wanted.items()
    }


def metric(server):
    with urlopen(server + "/metrics", timeout=10) as response:
        return parse_metrics(response.read().decode())


def complete(server, model, ids, salt):
    payload = {"model": model, "prompt": ids, "cache_salt": salt,
               "max_tokens": 16, "temperature": 0, "return_token_ids": True}
    result = post(server, "/v1/completions", payload)
    usage = result["usage"]
    assert usage["prompt_tokens"] == len(ids)
    assert 0 < usage["completion_tokens"] == len(result["choices"][0]["token_ids"])
    return result


def reset_local(server):
    for _ in range(40):
        if post(server, "/reset_prefix_cache?reset_running_requests=false&reset_external=false", {})["success"]:
            return
        time.sleep(0.5)
    raise RuntimeError("local cache reset did not complete")


def memory_sample(cgroup, root, name):
    events = dict(line.split() for line in (cgroup / "memory.events").read_text().splitlines())
    swap = int((cgroup / "memory.swap.current").read_text())
    host = {
        key: int(value)
        for key, value in re.findall(
            r"^(MemAvailable|Cached|Shmem|Unevictable|Mlocked|SwapFree):\s+(\d+)\s+kB$",
            Path("/proc/meminfo").read_text(), re.MULTILINE
        )
    }
    available = host["MemAvailable"]
    memory_stat = dict(line.split() for line in (cgroup / "memory.stat").read_text().splitlines())
    categories = ("anon", "file", "shmem", "file_mapped", "inactive_file", "active_file", "unevictable")
    state = {
        "events": events, "swap_bytes": swap, "host_available_kib": available,
        "host_meminfo_kib": host,
        "usage_bytes": int((cgroup / "memory.current").read_text()),
        "peak_usage_bytes": int((cgroup / "memory.peak").read_text()),
        "memory_stat_bytes": {key: int(memory_stat[key]) for key in categories},
        "memory_pressure": (cgroup / "memory.pressure").read_text().splitlines(),
        "io_stat": (cgroup / "io.stat").read_text().splitlines(),
    }
    (root / f"{name}.memory.json").write_text(json.dumps(state, indent=2) + "\n")
    assert int(events["oom"]) == int(events["oom_kill"]) == swap == 0
    assert available >= 7 * 2**20, "host memory headroom fell below 7 GiB"


def tokenize(server, model, text):
    return post(server, "/tokenize", {"model": model, "prompt": text, "add_special_tokens": False})["tokens"]


def run_probe(server, model, cgroup, root, expected):
    salt_prefix = f"hostkv-retention-{time.monotonic_ns()}"
    code = "\n".join(
        f"public sealed record WorkItem{i}(Guid Key, string Summary, DateTimeOffset Timestamp);"
        for i in range(7200)
    )
    common = []
    for start in range(0, len(code), 25000):
        common.extend(tokenize(server, model, code[start:start+25000]))
        if len(common) >= 130048:
            break
    assert len(common) >= 130048
    marker = (tokenize(server, model, "Verify this C# marker and answer only with the identifier Key.\n") + common)[:12288]
    memory_sample(cgroup, root, "before")
    marker_salt = f"{salt_prefix}-marker"
    first = complete(server, model, marker, marker_salt)
    (root / "primer.json").write_text(json.dumps(first, indent=2) + "\n")
    reset_local(server)
    before_control = metric(server)
    control = complete(server, model, marker, marker_salt)
    reset_local(server)
    before = metric(server)
    control_receipt = {
        "before": before_control,
        "after": before,
        "token_ids_match": first["choices"][0]["token_ids"] == control["choices"][0]["token_ids"],
        "external_hits": before["external_hits"] - before_control["external_hits"],
        "loaded_bytes": before["loads"] - before_control["loads"],
    }
    (root / "pre-fill-control.json").write_text(json.dumps(control_receipt, indent=2) + "\n")
    assert control_receipt["external_hits"] > 0, "marker was not restorable before cache pressure"
    assert control_receipt["loaded_bytes"] > 0, "marker replay did not load external data"
    progress = before
    for wave in range(12):
        prefix = tokenize(server, model, f"Independent migration review {wave}. Analyze this C# definition.\n")
        ids = (prefix + common)[:130048]
        salt = f"{salt_prefix}-fill-{wave}"
        result = complete(server, model, ids, salt)
        reset_local(server)
        progress = metric(server)
        memory_sample(cgroup, root, f"wave-{wave}")
        stored = progress["stores"] - before["stores"]
        print(json.dumps({"wave": wave, "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                          "completion_tokens": result["usage"]["completion_tokens"], "stores_delta": stored}), flush=True)
        if stored >= 14 * 2**30:
            break
    assert progress["stores"] - before["stores"] >= 14 * 2**30
    replay = complete(server, model, marker, marker_salt)
    after = metric(server)
    memory_sample(cgroup, root, "after")
    (root / "replay.json").write_text(json.dumps(replay, indent=2) + "\n")
    receipt = {"before_fill": before, "after_fill": progress, "after_replay": after,
               "token_ids_match": first["choices"][0]["token_ids"] == replay["choices"][0]["token_ids"],
               "external_hits": after["external_hits"] - progress["external_hits"],
               "loaded_bytes": after["loads"] - progress["loads"],
        "control_token_ids_match": control_receipt["token_ids_match"],
        "stored_during_fill_bytes": progress["stores"] - before["stores"]}
    (root / "summary.json").write_text(json.dumps(receipt, indent=2) + "\n")
    assert after["preemptions"] == before["preemptions"]
    assert control_receipt["token_ids_match"] and receipt["token_ids_match"], "output IDs changed"
    if expected == "evicted":
        assert receipt["external_hits"] == receipt["loaded_bytes"] == 0, receipt
    else:
        assert receipt["external_hits"] == control_receipt["external_hits"], receipt
        assert receipt["loaded_bytes"] == control_receipt["loaded_bytes"], receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="Dedicated loopback test server, without /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--cgroup", type=Path, required=True)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--expect", choices=("evicted", "retained"), required=True)
    args = parser.parse_args()
    endpoint = urlsplit(args.base_url)
    if (endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1"
            or endpoint.path not in ("", "/") or endpoint.port is None
            or endpoint.query or endpoint.fragment or endpoint.username is not None):
        parser.error("use a dedicated http://127.0.0.1:PORT qualification endpoint")
    root = args.capture_root
    root.mkdir(parents=True, exist_ok=False)
    run_probe(args.base_url.rstrip("/"), args.model, args.cgroup, root, args.expect)


if __name__ == "__main__":
    main()
