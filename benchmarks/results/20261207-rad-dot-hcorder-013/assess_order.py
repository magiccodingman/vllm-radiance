"""Keep scoped profiler evidence separate from reduction-order inference."""
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "20261207-rad-dot-hc-005"))
from assess_hc import main as assess_hc, exact_native_id


def linked_kernels(events):
    scopes = [e for e in events if e.get("name") == "radiance_stock_hc_down" and e.get("ph") == "X" and e.get("cat") == "user_annotation"]
    if len(scopes) != 1:
        raise ValueError("missing unique native projection profiler scope")
    scope = scopes[0]
    lower, upper = scope["ts"], scope["ts"] + scope["dur"]
    apis = {
        e["args"]["correlation"]: {"name": e["name"], "grid": e["args"].get("grid"),
                                    "block": e["args"].get("block")} for e in events
        if e.get("cat", "").startswith(("cuda_runtime", "cuda_driver", "hip_runtime", "hip_driver"))
        and e.get("ph") == "X" and lower <= e["ts"] <= upper
        and "correlation" in e.get("args", {})
    }
    kernels = [{"name": e["name"], "launch_api": apis.get(e["args"].get("correlation")),
                "grid": e["args"].get("grid"), "block": e["args"].get("block")}
               for e in events if e.get("cat") == "kernel"]
    cpu_ops = [e["name"] for e in events if e.get("cat") == "cpu_op"
               and e.get("ph") == "X" and lower <= e["ts"] <= upper]
    return {"cpu_ops": cpu_ops, "apis": [a for a in apis.values() if "LaunchKernel" in a["name"]],
            "kernels": kernels}


def main(run, baseline):
    serving = assess_hc(run, baseline)
    if not all(serving["fidelity"].values()):
        return {"fidelity": serving["fidelity"]}
    result = {"fidelity": serving["fidelity"], "ranks": {}}
    root = run / "target/captures"
    for rank in range(2):
        arms = {}
        for label in ("solo-trace", "mixed-trace"):
            path = root / f"stock-{label}-rank{rank}"
            metadata = json.loads(path.with_suffix(".metadata").read_text())
            owner = json.loads((run / "target" / f"{label}.json").read_text())[-1]["key"]
            if not exact_native_id(metadata.pop("owner"), "ie004-" + owner) or metadata["position"] != 12298:
                raise ValueError("mismatched profiled owner")
            trace = path.with_suffix(".json").read_bytes()
            kernels = linked_kernels(json.loads(trace)["traceEvents"])
            detail = root / f"indices-{label}-rank{rank}"
            selected = json.loads(detail.with_suffix(".json").read_text())
            for operand, expected in selected["operands"].items():
                actual = sha256((root / f"{detail.name}-{operand}.bin").read_bytes()).hexdigest()
                if actual != expected:
                    raise ValueError("index operand custody failed")
            replay = json.loads((root / f"{label}-replay-rank{rank}.json").read_text())
            if not replay["native_match"] or replay["normalized_sha256"] != selected["operands"]["activation"]:
                raise ValueError("trace arm replay differs")
            arms[label] = {"trace": metadata, "trace_sha256": sha256(trace).hexdigest(),
                           "launches": kernels, "selected": selected,
                           "weight_sha256": replay["weight_sha256"]}
        a, b = arms["solo-trace"], arms["mixed-trace"]
        if a["selected"]["operands"] != b["selected"]["operands"] or a["weight_sha256"] != b["weight_sha256"]:
            raise ValueError("stock trace operand fingerprints differ")
        result["ranks"][str(rank)] = arms
    return result


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2))
