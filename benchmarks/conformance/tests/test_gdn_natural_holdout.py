"""Check that speculative rows cannot hide gaps in emitted-token coverage."""

from pathlib import Path

import pytest


def test_natural_verifier_requires_each_emitted_causal_predecessor(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "benchmarks" / "bin"))
    monkeypatch.syspath_prepend(str(root / "benchmarks" / "conformance" / "native" / "stock_order"))
    from gdn_natural_holdout import require_emitted_coverage

    response = {"usage": {"prompt_tokens": 5}, "tokens": [20, 23, 42]}
    rows = [{"position": 4, "consumed": 17}, {"position": 5, "consumed": 20},
            {"position": 6, "consumed": 23}, {"position": 7, "consumed": 44}]
    assert require_emitted_coverage(response, rows) == 3
    with pytest.raises(ValueError, match="causal predecessor"):
        require_emitted_coverage(response, rows[:2] + rows[3:])
    with pytest.raises(ValueError, match="first emitted position"):
        require_emitted_coverage(response, rows[1:])
