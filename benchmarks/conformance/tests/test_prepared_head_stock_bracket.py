import io
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "results/20261208-ie-026/check_qwen4_forced_stock_modes.py"


def drain_checker(monkeypatch):
    monkeypatch.syspath_prepend(str(SOURCE.parent))
    return runpy.run_path(str(SOURCE))["await_drained_scores"]


def test_stock_bracket_waits_for_idle_and_late_native_rows(monkeypatch, tmp_path):
    wait = drain_checker(monkeypatch)
    raw = tmp_path / "logits.jsonl"
    raw.write_bytes(b"first row")
    clock = iter(range(20))
    response_count = 0

    def response(*args, **kwargs):
        nonlocal response_count
        response_count += 1
        if response_count == 3:
            raw.write_bytes(b"first row\nlate verifier row")
        running = 1 if response_count == 1 else 0
        return io.BytesIO(
            f'vllm:num_requests_running{{model_name="fixture"}} {running}\n'
            'vllm:num_requests_waiting{model_name="fixture"} 0\n'.encode()
        )

    monkeypatch.setitem(wait.__globals__, "urlopen", response)
    monkeypatch.setitem(wait.__globals__, "time", SimpleNamespace(
        monotonic=lambda: next(clock), sleep=lambda _: None
    ))
    wait(raw)
    assert response_count == 4


def test_stock_bracket_rejects_missing_waiting_telemetry(monkeypatch, tmp_path):
    wait = drain_checker(monkeypatch)
    raw = tmp_path / "logits.jsonl"
    raw.write_bytes(b"row")
    monkeypatch.setitem(wait.__globals__, "urlopen",
                        lambda *_a, **_k: io.BytesIO(b"vllm:num_requests_running 0\n"))
    clock = iter((0, 1, 2, 30))
    monkeypatch.setitem(wait.__globals__, "time", SimpleNamespace(
        monotonic=lambda: next(clock), sleep=lambda _: None
    ))
    with pytest.raises(ValueError, match="drained request boundary"):
        wait(raw)
