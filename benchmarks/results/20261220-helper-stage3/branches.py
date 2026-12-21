"""Measure independent turns after a verified common C# history is admitted."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, str(Path("benchmarks/bin").resolve()))
from run_serving_capacity import make_prompts, token_hash


def measure(dest, total, count, blocks):
    cached = blocks * 2176
    out = 1024
    length = total - out
    args = SimpleNamespace(endpoint="http://127.0.0.1:18746", model="qwen4-dev",
                           concurrency=count + 1, input_tokens=length)
    base, *rest = make_prompts(args)
    prompts = [base[:cached] + row[:length - cached] for row in rest]
    assert len({token_hash(p) for p in [base, *prompts]}) == count + 1
    salt = f"{dest.parent.name}-prefix-{total}"
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        for label, batch, required in (("prime", [base[:cached + 1]], 0), ("branch", prompts, cached)):
            bundle = Path(tmp) / f"{label}.json"
            bundle.write_text(json.dumps(dict(schema=1, input_tokens=len(batch[0]),
                prompts=batch, sha256=list(map(token_hash, batch))), separators=(",", ":")))
            path = dest / f"cap-{total}-{label}.json"
            subprocess.run([sys.executable, "-B", "benchmarks/bin/run_serving_capacity.py",
                            "--model", args.model, "--input-tokens", str(len(batch[0])),
                            "--output-tokens", str(out if required else 1), "--concurrency", str(len(batch)),
                            "--request-timeout", "380", "--salt", salt,
                            "--expected-cached-tokens", str(required),
                            "--replay-prompts", str(bundle), "--output", str(path)], check=True)
            receipt = json.loads(path.read_text())
            print(total, label, receipt["peak_active"], receipt["aggregate_output_tps"],
                  receipt["p95_ttft_s"], flush=True)


if __name__ == "__main__":
    measure(Path(sys.argv[1]), 128000, 16, 58)
    measure(Path(sys.argv[1]), 262144, 8, 119)
