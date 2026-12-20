"""Print a single matched comparison cell. Only --run contacts the endpoint."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

CELLS = {8: (1, 2, 4, 8), 32: (1, 2, 4, 8), 64: (1, 2, 4), 128: (1, 2), 256: (1,)}


def command(a):
    if a.concurrency not in CELLS[a.context]:
        raise ValueError("outside initial screening grid")
    return [
        sys.executable,
        str(Path(__file__).with_name("vllm_bench_serve.py")),
        "--backend",
        "openai",
        "--base-url",
        a.url,
        "--endpoint",
        "/v1/completions",
        "--model",
        a.model,
        "--tokenizer",
        a.tokenizer,
        "--seed",
        "35",
        "--dataset-name",
        "random",
        "--random-range-ratio",
        "0",
        "--random-input-len",
        str(a.context * 1024 - 128),
        "--random-output-len",
        "128",
        "--max-concurrency",
        str(a.concurrency),
        "--num-prompts",
        str(2 * a.concurrency),
        "--num-warmups",
        str(a.concurrency),
        "--ignore-eos",
        "--save-result",
        "--save-detailed",
        "--result-dir",
        str(a.out),
        "--result-filename",
        "raw.json",
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--context", type=int, choices=CELLS, default=8)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--url", default="http://127.0.0.1:18085")
    p.add_argument("--model", default="qwen4-35b-a3b")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", action="store_true")
    p.add_argument("--identity", type=Path, help="JSON experiment manifest")
    a = p.parse_args()
    cmd = command(a)
    if not a.run:
        print(json.dumps(cmd))
        return
    if not a.identity:
        p.error("--run requires --identity")
    identity = json.loads(a.identity.read_text())
    for key in ("runtime", "checkpoint", "tp", "draft", "kv", "engram", "launch"):
        if key not in identity or identity[key] in ("", None):
            p.error("missing identity field " + key)
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "command.json").write_text(
        json.dumps({"command": cmd, "identity": identity}, indent=2)
    )
    subprocess.run(cmd, check=True)
    data = json.loads((a.out / "raw.json").read_text())
    n = a.concurrency * 2
    if (
        data["completed"] != n
        or data.get("failed", 0)
        or data["input_lens"] != [1024 * a.context - 128] * n
        or data["output_lens"] != [128] * n
    ):
        raise SystemExit("incomplete or mismatched request lengths, inspect raw.json")


if __name__ == "__main__":
    main()
