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


@pytest.mark.parametrize(
    ("native_rows", "alter_peer", "failure"),
    [(2, False, None), (1, False, "overlapping native peer"), (2, True, "peer's live scores")],
)
def test_peer_assessor_distinguishes_native_overlap_and_peer_fidelity(
    monkeypatch, tmp_path, native_rows, alter_peer, failure
):
    import json

    source = SOURCE.with_name("assess_prepared_head_peer.py")
    monkeypatch.syspath_prepend(str(source.parent))
    assess = runpy.run_path(str(source))["assess"]
    evidence = tmp_path / "observer/forced-mode"
    evidence.mkdir(parents=True)

    def write(path, value):
        path.write_text(json.dumps(value))

    def report(identity, start, key):
        return dict(mode="dflash", history_sha256=identity, committed=16, rows=[
            dict(position=p, native_rows_for_request=1, dtype="torch.bfloat16", sha256=f"{key}-{p}")
            for p in range(start, start + 16)
        ])

    focal = report("focal", 48, "canonical")
    peer = report("peer", 57, "stock-peer")
    stock = {"focal": report("focal", 48, "stock-focal"), "peer": peer}
    prepared = {"focal": focal, "peer": report("peer", 57, "altered") if alter_peer else peer}
    write(evidence / "peer-bracket.json", dict(before=stock, prepared=prepared, after=stock))
    write(tmp_path / "mode-results.json", focal)
    (tmp_path / "exit-status.txt").write_text("0")
    write(tmp_path / "restored-stream.json", dict(done=True, content_chunks=2, finish_events=1))
    for rank in (0, 1):
        for position in range(48, 64):
            write(evidence / f"prepared-head-{position}-rank-{rank}.json", dict(
                rank=rank, positions=[position], native_rows=native_rows, focal_start=0,
                peer_unchanged=native_rows == 2, first_use=position == 48, focal_reference_checked=position == 49,
            ))
    solo = dict(history_sha256="focal", raw_logits={"dflash": focal["rows"]})
    reference = dict(stock_focal=stock["focal"], stock_peer=peer, rank_assembly_matches_raw_logits=True)
    if failure:
        with pytest.raises(ValueError, match=failure):
            assess(tmp_path, solo, reference)
    else:
        result = assess(tmp_path, solo, reference)
        assert result["peer_full_raw_logits_exact"]
        assert result["focal_differences_from_standalone"] == []
        assert len(result["mixed"][0]) == 16

        reference["stock_peer"] = report("peer", 57, "different-frozen-stock")
        with pytest.raises(ValueError, match="independently certified controls"):
            assess(tmp_path, solo, reference)
