from pathlib import Path


def test_short_panel_seals_lookahead_after_the_compared_output(monkeypatch):
    benchmarks = Path(__file__).parents[2]
    monkeypatch.syspath_prepend(str(benchmarks / "bin"))
    monkeypatch.syspath_prepend(str(benchmarks / "conformance" / "native" / "stock_order"))
    from run_short_forced_panel import history_with_lookahead

    expected = (3, 4, 5)
    history = history_with_lookahead((1, 2), expected)
    assert history.suffix[:len(expected)] == expected
    assert history.suffix[len(expected):] == (5,) * 8
    assert history.decisions(range(3, 11), [4] + [5] * 7, 8) == [5] * 8


def test_projection_window_requires_both_ranks_and_no_missing_row(monkeypatch):
    import pytest

    benchmarks = Path(__file__).parents[2]
    monkeypatch.syspath_prepend(str(benchmarks / "bin"))
    monkeypatch.syspath_prepend(str(benchmarks / "conformance" / "native" / "stock_order"))
    from assess_short_forced_panel import require_family_window

    call = dict(site=4, role="attn", rows=8, positions=[18, 19])
    assert require_family_window([[call], [call]], [18, 19], 1, "hc")["positions"] == 2
    with pytest.raises(ValueError, match="missing"):
        require_family_window([[call], [call]], [18, 19, 20], 1, "hc")
    with pytest.raises(ValueError, match="differed"):
        require_family_window([[call], []], [18, 19], 1, "hc")


def test_focal_operands_are_comparable_at_nonzero_verifier_offset(monkeypatch):
    benchmarks = Path(__file__).parents[2]
    monkeypatch.syspath_prepend(str(benchmarks / "conformance" / "native" / "stock_order"))
    from assess_passive_state import compare_state

    names = ("layer2-entry-qkvz", "layer2-entry-conv-window", "layer2-entry-recurrent-entry")
    target = {(25, name): dict(verifier_offset=0, sha256="same") for name in names}
    verifier = {(25, name): dict(verifier_offset=3, sha256="same") for name in names}
    measured = {row["boundary"]: row for row in compare_state(target, verifier)}
    assert measured[names[0]]["equal_bytes"] is True
    assert measured[names[0]]["verifier_offsets"] == [0, 3]
    assert all(measured[name]["equal_bytes"] is None for name in names[1:])


def test_recurrent_predecessor_must_match_the_focal_verifier_offset(monkeypatch):
    import pytest

    benchmarks = Path(__file__).parents[2]
    monkeypatch.syspath_prepend(str(benchmarks / "conformance" / "native" / "stock_order"))
    from assess_passive_state import compare_state

    entry = (25, "layer2-entry-recurrent-entry")
    write = (25, "layer2-entry-recurrent-predecessor-write")
    target = {entry: dict(verifier_offset=0, sha256="target")}
    verifier = {
        entry: dict(verifier_offset=3, sha256="earlier"),
        write: dict(verifier_offset=3, sha256="target"),
    }
    match = compare_state(target, verifier)[0]
    assert match["equal_bytes"] is None
    assert match["materialized_predecessor_equal_bytes"] is True

    verifier[write]["sha256"] = "different"
    assert compare_state(target, verifier)[0]["materialized_predecessor_equal_bytes"] is False
    verifier[write]["verifier_offset"] = 2
    with pytest.raises(ValueError, match="does not match focal verifier offset"):
        compare_state(target, verifier)


def test_offset_state_gate_requires_both_rank_captures_at_the_expected_row(monkeypatch):
    import pytest

    benchmarks = Path(__file__).parents[2]
    monkeypatch.syspath_prepend(str(benchmarks / "conformance" / "native" / "stock_order"))
    from assess_short_forced_panel import require_offset_state

    capture = dict(position=25, boundary="layer2-entry-conv-logical-focal",
                   verifier_offsets=[0, 3], equal_bytes=False)
    assert require_offset_state([[capture], [capture]], 25, 3)[0]["convolution_exact"] is False
    with pytest.raises(ValueError, match="both tensor-parallel ranks"):
        require_offset_state([[capture]], 25, 3)
    with pytest.raises(ValueError, match="expected offset"):
        require_offset_state([[capture], [capture]], 25, 2)
    with pytest.raises(ValueError, match="expected offset"):
        require_offset_state([[capture], [capture]], 25, 3, layer=25)
    layer25 = dict(capture, boundary="layer25-entry-conv-logical-focal", equal_bytes=True)
    assert require_offset_state([[layer25], [layer25]], 25, 3, layer=25)[0]["convolution_exact"] is True
    with pytest.raises(ValueError, match="missing materialized recurrent"):
        require_offset_state([[capture], [capture]], 25, 3, recurrent=True)


def test_focal_component_comparison_distinguishes_missing_and_different(monkeypatch):
    benchmarks = Path(__file__).parents[2]
    monkeypatch.syspath_prepend(str(benchmarks / "conformance" / "native" / "stock_order"))
    from assess_short_forced_panel import compare_focal_components

    rows = [dict(position=25, boundary="layer2-component-post-convolution",
                 label="held-target", sha256="a"),
            dict(position=25, boundary="layer2-component-post-convolution",
                 label="held-width3", sha256="b"),
            dict(position=25, boundary="layer2-component-recurrent-output",
                 label="held-width3", sha256="c")]
    report = {row["stage"]: row for row in compare_focal_components(rows)}
    assert report["post-convolution"]["equal_bytes"] is False
    assert report["recurrent-output"]["equal_bytes"] is None
    assert report["recurrent-output"]["captured"] == [False, True]


def test_norm_replay_requires_the_observed_local_projection_operand(monkeypatch):
    import pytest

    benchmarks = Path(__file__).parents[2]
    monkeypatch.syspath_prepend(str(benchmarks / "conformance" / "native" / "stock_order"))
    from assess_short_forced_panel import compare_norm_replay

    rows = []
    for label, live in (("held-target", "solo"), ("held-width3", "mixed")):
        for stage, digest in (("norm-weight", "loaded"), ("norm-single-row", "solo"),
                              ("norm-live-row", live), ("projection-operand", live),
                              ("projection-rank-local", live)):
            rows.append(dict(position=25, label=label, boundary=f"layer25-component-{stage}",
                             sha256=digest, shape=[2, 32], strides=[32, 1],
                             backend="UnquantizedLinearMethod", reduce_results=False))
    result, = compare_norm_replay(rows)
    assert result["compared"]["norm-single-row"]
    assert result["target_live_matches_single"]
    assert not result["verifier_live_matches_single"]
    with pytest.raises(ValueError, match="incomplete paired"):
        compare_norm_replay(rows[:-1])
    rows[-2]["sha256"] = "stale"
    with pytest.raises(ValueError, match="did not match the live norm row"):
        compare_norm_replay(rows)


def test_fixed_tile_receipt_compares_the_isolated_oracle_and_stock(monkeypatch):
    import pytest

    benchmarks = Path(__file__).parents[2]
    monkeypatch.syspath_prepend(str(benchmarks / "conformance" / "native" / "stock_order"))
    from assess_short_forced_panel import compare_norm_replay

    rows = []
    for label, live, stock_tile in (("held-target", "oracle", 1), ("held-width3", "mixed", 2)):
        for stage, digest in (("norm-weight", "weight"), ("norm-single-row", "oracle"),
                              ("norm-live-row", live), ("projection-operand", live),
                              ("projection-rank-local", live), ("norm-fixed-tile", "oracle")):
            rows.append(dict(position=25, label=label, boundary=f"layer25-component-{stage}",
                             sha256=digest, shape=[2, 32], strides=[32, 1],
                             backend="UnquantizedLinearMethod", reduce_results=True,
                             rows_per_block=1, stock_rows_per_block=stock_tile))
    receipt, = compare_norm_replay(rows)
    assert receipt["fixed_tile_cross_arm_exact"] is True
    assert receipt["fixed_tile"][1] == dict(rows_per_block=1, stock_rows_per_block=2,
                                            matches_single=True, matches_live=False)
    with pytest.raises(ValueError, match="incomplete paired fixed-tile"):
        compare_norm_replay(rows[:-1])


def test_norm_intervention_requires_rank_isolation_and_reports_peer_drift(monkeypatch):
    import pytest

    benchmarks = Path(__file__).parents[2]
    monkeypatch.syspath_prepend(str(benchmarks / "conformance" / "native" / "stock_order"))
    from assess_short_forced_panel import assess_norm_intervention

    first = dict(position=25, substituted=[False, True], effective_norm_exact=True,
                 fixed_candidate=[False, True], compared={"norm-weight": True})
    second = dict(first, substituted=[False, False], fixed_candidate=[False, False])
    focal = {"short_csharp": [dict(position=25, exact=[True, True, True])]}
    report = dict(
        gdn_norm_replay_by_rank=[[first], [second]],
        frozen_control=dict(new_verifier_vs_frozen_target=focal, new_target_vs_frozen_target=focal),
        positions_vs_unmodified_width3={"language_neutral": [dict(exact=[True]), dict(exact=[False])]},
        schedule_exact_vs_prior=dict(target=False, width3=True),
    )
    result = assess_norm_intervention(report, 25)
    assert result["fixed_candidate"]
    assert result["focal_logit_and_heads_exact"] == [True, True, True]
    assert (result["peer_exact"], result["peer_compared"]) == (1, 2)
    assert not result["same_target_schedule"]

    second["substituted"] = [False, True]
    with pytest.raises(ValueError, match="only verifier rank zero"):
        assess_norm_intervention(report, 25)


def test_paired_admission_releases_both_requests_in_sealed_order(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    benchmarks = Path(__file__).parents[2]
    monkeypatch.syspath_prepend(str(benchmarks / "conformance" / "native" / "stock_order"))
    import paired_admission

    owners = ["ie004-" + digit * 16 for digit in ("a", "b")]
    marker = tmp_path / "pair.json"
    marker.write_text(json.dumps(owners))
    monkeypatch.setattr(paired_admission, "PLAN", marker)
    scheduler = SimpleNamespace(requests={})
    requests = [SimpleNamespace(request_id=f"cmpl-{owner}-0-12345678", resumable=False)
                for owner in owners]
    admitted = []
    paired_admission.admit(scheduler, requests[1], admitted.append)
    assert admitted == []
    paired_admission.admit(scheduler, requests[0], admitted.append)
    assert admitted == requests
    assert scheduler._ie024_pending_pair is None
