"""Summarize intact RCCL tuning lines without exporting private server logs."""
import json
import re
from collections import Counter
from pathlib import Path


def summarize(path):
    log = path.read_text(errors="replace")
    choices = Counter(re.findall(
        r"NCCL INFO ((?:AllGather|AllReduce): \d+ Bytes -> Algo \w+ proto \w+ "
        r"channel\{Lo\.\.Hi\}=\{\d+\.\.\d+\})", log))
    return {
        "choices": {k: v for k, v in sorted(choices.items())
                    if k.startswith(("AllGather: 993280 ", "AllGather: 1986560 ",
                                     "AllReduce: 16384 ", "AllReduce: 32768 "))},
        "model_gib": re.findall(r"Model loading took ([\d.]+) GiB", log),
        "graph_gib": re.findall(r"Graph capturing finished in \d+ secs, took ([\d.]+) GiB", log),
        "kv_tokens": re.findall(r"GPU KV cache size: ([\d,]+) tokens", log),
    }


if __name__ == "__main__":
    import sys
    records = json.load(sys.stdin)
    output = {}
    for d in [r["run"] for r in records] + ["ie027-thinkbudget-SZcJ1gMH/draft"]:
        path = Path(d, "server.log")
        rows = re.findall(r"Worker_TP([01]) pid=\d+\).*?Graph capturing finished in \d+ secs, took ([\d.]+) GiB",
                          path.read_text(errors="replace"))
        if sorted(rank for rank, _ in rows) != ["0", "1"]:
            raise ValueError(d)
        output[d] = dict(rows)
    controls = {d: summarize(Path(d, "server.log")) for d in output if "rcclpair" in d}
    print(json.dumps(dict(graph_gib_by_rank=output, rccl=controls), indent=2))
