"""Check that a state capture reproduces its sealed natural failure."""

import argparse
import json
from pathlib import Path

from .diagnostic_contract import DiagnosticError, authenticate, private_json, seal, write_private
from .natural_telemetry import load_steps, request_telemetry


def _decision_trace(telemetry, position):
    matches = [row for row in telemetry["verifier_rows"] if position in row["positions"]]
    if len(matches) != 1:
        raise DiagnosticError("decision row is missing or ambiguous in native trace")
    row, = matches
    return {key: value for key, value in row.items() if key != "request"}


def _wire(outputs):
    return [{key: output[key] for key in ("ids", "text", "finish", "cached")} for output in outputs]


def assess_capture(plan, off, on, logs, side):
    authenticate(plan)
    history = plan["histories"][side]
    if len(off["outputs"]) != 2 or len(on["outputs"]) != 2:
        raise DiagnosticError("state capture requires both natural peer requests")
    position = plan["decision_position"]
    index = plan["request_index"]
    expected = history["observed_native_step"]
    expected = {key: value for key, value in expected.items() if key != "request"}
    arms = []
    for wave in (off, on):
        request = wave["outputs"][index]["request_id"]
        peer = wave["outputs"][1 - index]["request_id"]
        if request == peer:
            raise DiagnosticError("duplicate capture request identity")
        trace = request_telemetry(request, peer, *logs)
        arms.append({
            "observed_peer_outputs": all(
                output["ids"] == fixture["observed_completion"]
                for output, fixture in zip(wave["outputs"], history["peers"], strict=True)
            ),
            "arrival_order": wave["arrival_first_index"] == history["arrival_first_index"],
            "decision_trace": _decision_trace(trace, position) == expected,
            "schedule": [
                [(r["request"] == trace["request"], r["before"], r["prompt"],
                  r["scheduled"], r["drafts"]) for r in step["rows"]]
                for step in trace["schedule"]
            ],
        })
    wire_equal = _wire(off["outputs"]) == _wire(on["outputs"])
    schedule_equal = arms[0].pop("schedule") == arms[1].pop("schedule")
    return seal({
        "schema": "radiance/natural-capture-fidelity/v1",
        "replay_plan_sha256": plan["sha256"],
        "side": side,
        "wire_equal": wire_equal,
        "schedule_equal": schedule_equal,
        "probe_off": arms[0],
        "probe_on": arms[1],
        "passed": wire_equal and schedule_equal and all(all(arm.values()) for arm in arms),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "probe_off", "probe_on", "server_log", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--side", choices=("left", "right"), required=True)
    args = parser.parse_args()
    result = assess_capture(
        private_json(args.plan), private_json(args.probe_off), private_json(args.probe_on),
        load_steps(args.server_log), args.side,
    )
    write_private(args.output, result)
    print(json.dumps(result))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
