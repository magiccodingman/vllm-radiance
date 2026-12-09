from qwen_r9700_lab.diagnostic_contract import seal
from qwen_r9700_lab.natural_capture_fidelity import assess_capture


def test_capture_rejects_changed_native_decision_or_peer_wire():
    decision = {"positions": [42, 43], "sampled_ids": [17]}
    plan = seal({
        "request_index": 0,
        "decision_position": 42,
        "histories": {"right": {
            "observed_native_step": {**decision, "request": "original"},
            "arrival_first_index": 0,
            "peers": [{"observed_completion": [17]}, {"observed_completion": [2]}],
        }},
    })
    off, on, scheduled, verifier = None, None, [], {}
    for mode in ("off", "on"):
        request, peer = f"{mode}-target", f"{mode}-peer"
        native = f"cmpl-{request}-0-01234567"
        scheduled.append([
            {"request": identifier, "before": 42, "prompt": 41, "scheduled": 2, "drafts": 1}
            for identifier in (native, f"cmpl-{peer}-0-01234567")
        ])
        verifier[native] = [{**decision, "request": native}]
        wave = {"arrival_first_index": 0, "outputs": [
            {"request_id": identifier, "ids": [token], "cached": 32, "text": str(token), "finish": "length"}
            for identifier, token in ((request, 17), (peer, 2))
        ]}
        if mode == "off":
            off = wave
        else:
            on = wave
    assert assess_capture(plan, off, on, (scheduled, verifier), "right")["passed"]
    native = "cmpl-on-target-0-01234567"
    verifier[native][0]["sampled_ids"] = [9]
    assert not assess_capture(plan, off, on, (scheduled, verifier), "right")["passed"]
    verifier[native][0]["sampled_ids"] = [17]
    on["outputs"][1]["text"] = "changed"
    assert not assess_capture(plan, off, on, (scheduled, verifier), "right")["passed"]
