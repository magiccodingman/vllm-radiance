import pytest

from qwen_r9700_lab.diagnostic_contract import DiagnosticError
from qwen_r9700_lab.natural_telemetry import committed_position_row, committed_verifier_row, request_telemetry


def test_verifier_commit_excludes_inactive_buffer_and_counts_drafts():
    row = {"positions": [10, 11, 12, 13], "input_ids": [4, 5, 6, 7],
           "num_sampled": 2, "sampled_ids": [5, 8, -999, 564657]}
    actual = committed_verifier_row(row)
    assert actual["sampled_ids"] == [5, 8]
    assert actual["proposed_ids_from_input"] == [5, 6, 7]
    assert (actual["accepted_draft_count"], actual["rejected_draft_count"]) == (1, 2)
    with pytest.raises(DiagnosticError):
        committed_verifier_row({**row, "sampled_ids": [9, 8]})


def test_join_rejects_ambiguous_and_stale_ids():
    step = lambda suffix: [{"request": "cmpl-a-0-" + suffix, "scheduled": 1}]
    assert request_telemetry("a", "b", [step("01234567")], {})["request"].endswith("01234567")
    with pytest.raises(DiagnosticError):
        request_telemetry("missing", "b", [step("01234567")], {})
    with pytest.raises(DiagnosticError):
        request_telemetry("a", "b", [step("01234567"), step("abcdef12")], {})


def test_committed_position_ignores_rejected_overlap():
    rejected = {"positions": [10, 11, 12, 13], "num_sampled": 1}
    committed = {"positions": [11, 12, 13, 14], "num_sampled": 3}
    assert committed_position_row([rejected, committed], 12) == (committed, 1)
    with pytest.raises(DiagnosticError, match="missing or ambiguous"):
        committed_position_row([rejected, committed], 14)
    with pytest.raises(DiagnosticError, match="missing or ambiguous"):
        committed_position_row([committed, committed], 12)


def test_owned_prefill_pair_rejects_serial_cache_padding_and_wrong_owner():
    import pytest

    from qwen_r9700_lab.diagnostic_contract import DiagnosticError
    from qwen_r9700_lab.natural_telemetry import owned_prefill_pair

    owners = ["first", "peer"]
    native = ["cmpl-first-0123abcd", "cmpl-peer-0123abcd"]
    starts = [0, 3, 6]
    positions = [0, 1, 2, 0, 1, 2]
    assert owned_prefill_pair(owners, native, starts, positions, tokens=3) == {
        "first": (0, 3), "peer": (3, 6),
    }
    for names, boundaries, pos in (
        (native[:1], starts, positions),
        (native[::-1], starts, positions),
        ([native[0], "cmpl-peer-0123abcd-extra"], starts, positions),
        (native, [0, 2, 6], positions),
        (native, starts, [1, 2, 3, 0, 1, 2]),
        (native, starts, positions + [0]),
    ):
        with pytest.raises(DiagnosticError):
            owned_prefill_pair(owners, names, boundaries, pos, tokens=3)


def test_execution_coverage_rejects_eager_fallback_and_duplicate_positions():
    from qwen_r9700_lab.natural_telemetry import require_execution_mode_coverage

    prefill = {"mode": "PIECEWISE", "positions": {"focal": [0, 1], "peer": [0, 1]}}
    decode = {"mode": "FULL", "positions": {"focal": [2], "peer": [2]}}
    expected = {0: "PIECEWISE", 1: "PIECEWISE", 2: "FULL"}
    owners = ("focal", "peer")
    assert require_execution_mode_coverage([prefill, decode], owners, expected) == {
        owner: {"PIECEWISE": 2, "FULL": 1} for owner in owners
    }
    with pytest.raises(DiagnosticError, match="differ"):
        require_execution_mode_coverage([{**prefill, "mode": "NONE"}, decode], owners, expected)
    with pytest.raises(DiagnosticError, match="duplicate"):
        require_execution_mode_coverage([prefill, prefill, decode], owners, expected)


def test_exact_native_id_recognizes_chat_transport_without_matching_other_owners():
    from qwen_r9700_lab.natural_telemetry import exact_native_id

    assert exact_native_id("chatcmpl-owner-01234567", "owner")
    assert exact_native_id("chatcmpl-owner-0-01234567", "owner")
    assert not exact_native_id("chatcmpl-owner-other-01234567", "owner")
    assert not exact_native_id("chatcmpl-owner-01234567-extra", "owner")


def test_emitted_target_observations_validate_prompt_end_and_consumed_history():
    from qwen_r9700_lab.natural_telemetry import emitted_target_observations

    prompt = [4, 5]
    reply = {"usage": {"prompt_tokens": 2}, "tokens": [6, 7]}
    rows = [{"position": 1, "consumed": 5, "sha256": "a" * 64},
            {"position": 2, "consumed": 6, "sha256": "b" * 64}]
    result = emitted_target_observations("owner", "scores", prompt, reply, rows)
    assert len(result) == 2 and result[0].history_sha256 != result[1].history_sha256
    assert result[0].output_sha256 == "a" * 64
    changed = [{**rows[0], "consumed": 9}, rows[1]]
    with pytest.raises(DiagnosticError, match="sealed prefix"):
        emitted_target_observations("owner", "scores", prompt, reply, changed)
