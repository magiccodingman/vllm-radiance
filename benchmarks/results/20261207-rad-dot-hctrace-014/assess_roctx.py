"""Bind worker-local ROCTx ranges to HIP dispatch and registered code objects."""
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "20261207-rad-dot-hc-005"))
from assess_hc import main as assess_hc, exact_native_id


def correlate(report, marker):
    strings = report["strings"]["marker_api"]
    markers = [x["key"] for x in strings if x["value"] == marker]
    identity, = markers
    buffer = report["buffer_records"]
    scope, = [r for r in buffer["marker_api"] if r["correlation_id"]["internal"] == identity]
    if scope["thread_id"] != report["metadata"]["pid"]:
        raise ValueError("ROCTx projection scope not on expected worker thread")
    launch_ids = {
        r["correlation_id"]["internal"]: r for r in buffer["hip_api"]
        if r["correlation_id"]["ancestor"] == identity and r["thread_id"] == scope["thread_id"]
    }
    calls = [r for r in buffer["kernel_dispatch"]
             if r["correlation_id"]["internal"] in launch_ids
             and r["correlation_id"]["external"] == identity
             and scope["start_timestamp"] <= r["start_timestamp"] <= r["end_timestamp"] <= scope["end_timestamp"]]
    call, = calls
    info = call["dispatch_info"]
    symbol, = [r for r in report["kernel_symbols"] if r["kernel_id"] == info["kernel_id"]]
    obj, = [r for r in report["code_objects"] if r["code_object_id"] == symbol["code_object_id"]]
    if info["agent_id"] != obj["agent_id"]:
        raise ValueError("kernel dispatch and code object agents differ")
    launch = launch_ids[call["correlation_id"]["internal"]]
    parsed = {
        "range_id": identity, "launch_id": call["correlation_id"]["internal"],
        "launch_operation": launch["operation"], "kernel": symbol["formatted_kernel_name"],
        "kernel_symbol": symbol["kernel_name"], "grid_size": info["grid_size"],
        "workgroup_size": info["workgroup_size"], "agent_id": info["agent_id"],
        "code_object_id": obj["code_object_id"], "code_object_uri": obj["uri"],
        "load_size": obj["load_size"], "memory_size": obj.get("memory_size"),
        "storage_type": obj["storage_type"],
    }
    return parsed


def main(run, baseline):
    native = assess_hc(run, baseline)
    if not all(native["fidelity"].values()):
        raise ValueError("marked trace changed frozen response")
    receipt = {"fidelity": native["fidelity"], "ranks": {}}
    captures = run / "target/captures"
    for rank in range(2):
        labels = ("solo-trace", "mixed-trace")
        scopes = [json.loads((captures / f"roctx-{label}-rank{rank}.json").read_text()) for label in labels]
        pid = scopes[0]["pid"]
        if any(s["pid"] != pid or s["rank"] != rank for s in scopes):
            raise ValueError("rank worker changed")
        trace = captures / "profiler" / f"{pid}_results.json"
        with trace.open("rb") as stream:
            from hashlib import file_digest
            trace_sha = file_digest(stream, "sha256").hexdigest()
        profile, = json.loads(trace.read_text())["rocprofiler-sdk-tool"]
        if profile["metadata"]["pid"] != pid:
            raise ValueError("profiler process identity drift")
        arms = []
        for label, scope in zip(labels, scopes, strict=True):
            reply = json.loads((run / "target" / f"{label}.json").read_text())[-1]
            replay = json.loads((captures / f"{label}-replay-rank{rank}.json").read_text())
            if not exact_native_id(scope.pop("owner"), "ie004-" + reply["key"]):
                raise ValueError("wrong marked request")
            if scope["activation"] != replay["normalized_sha256"] or scope["weight"] != replay["weight_sha256"]:
                raise ValueError("marked operands differ from exact replay")
            index_trace = json.loads((captures / f"indices-{label}-rank{rank}.json").read_text())
            for name, expected in index_trace["operands"].items():
                path = captures / f"indices-{label}-rank{rank}-{name}.bin"
                if sha256(path.read_bytes()).hexdigest() != expected:
                    raise ValueError("changed two-index operand")
            arms.append({"scope": scope, "dispatch": correlate(profile, scope["marker"]),
                         "index_trace": index_trace})
        receipt["ranks"][str(rank)] = {"trace_sha256": trace_sha, "arms": arms}
        del profile
    return receipt


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2))
