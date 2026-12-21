"""Recompute client-side concurrency and throughput from an archived receipt."""
import json
import sys


def summarize(wave):
    streams = wave["rows"]
    # Half-open intervals exclude a request ending precisely as another begins.
    peak = max(sum(r["first"] <= t < r["end"] for r in streams)
               for t in (s["first"] for s in streams))
    usage = [s["usage"] for s in streams]
    cache = [u.get("prompt_tokens_details", {}).get("cached_tokens") for u in usage]
    inferred = wave["delta"].get("vllm:prefix_cache_hits_total")
    return dict(name=wave["name"], submitted=len(streams),
                running=wave["peak"]["vllm:num_requests_running"], streams=peak,
                all_open_s=wave["overlap"], output_tps=sum(u["completion_tokens"] for u in usage)/wave["wall"],
                p95_first=wave["ttft"]["p95"], median_decode=wave["decode"]["p50"],
                min_cached=min(cache) if None not in cache else None,
                cache_verified=None not in cache and sum(cache)==inferred,
                preemptions=wave["delta"].get("vllm:num_preemptions_total"))


if __name__ == "__main__":
    for fn in sys.argv[1:]:
        with open(fn) as source:
            for i, arm in enumerate(json.load(source)["arms"]):
                for wave in arm.get("records", []):
                    if "rows" in wave:
                        print(json.dumps(dict(file=fn, arm=i, **summarize(wave))))
