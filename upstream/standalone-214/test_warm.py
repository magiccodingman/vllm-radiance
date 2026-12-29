"""Exercise the scoring path without inference, external dependencies or user data."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import warm_scores
import warm_seed


class WarmTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a, self.b = (Path(tmp.name) / s for s in ("a", "b"))
        self.capture(self.a)
        self.capture(self.b)

    def capture(self, path, token=5, identity="h"):
        path.mkdir(exist_ok=True)
        for t in range(3):
            n = 156 if t else 32
            cached = 4096 if t else 0
            ids = [4] * (n - 1) + [token]
            row = {
                "i": 0,
                "ttft": 1.0,
                "duration": 2.0,
                "gap": 0.5,
                "prompt": 5000,
                "cached": cached,
                "prefill": 5000 - cached,
                "match": True,
                "output": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            }
            report = {
                "stats": {"turn": t, "elapsed": 2.0 * t if t else 4.0},
                "rows": [row],
            }
            (path / f"turn{t}.json").write_text(json.dumps(report))
            usage = {
                "prompt_tokens": 5000,
                "completion_tokens": n,
                "prompt_tokens_details": {"cached_tokens": cached},
            }
            (path / f"1-turn{t}.0.json").write_text(
                json.dumps(
                    {
                        "input_sha": identity,
                        "tokens": ids,
                        "usage": usage,
                        "finish": "length",
                        "arrivals": [1.0] * n,
                    }
                )
            )

    def test_cold_excluded_and_time_weighted(self):
        result = warm_scores.summarize(self.a, 2, 1)["warm"]
        self.assertEqual(
            (result["turns_min"], result["tps"], result["prefill"]), (20, 52, 1808)
        )
        self.assertFalse(warm_scores.validate_pair(self.a, self.b, 2, 1))

    def test_refuse_unmatched(self):
        self.capture(self.b, identity="other")
        with self.assertRaisesRegex(ValueError, "prompt mismatch"):
            warm_scores.validate_pair(self.a, self.b, 2, 1)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            warm_scores.summarize(self.a, 2, 2)

    def test_last_token_fork_even_when_summary_claims_match(self):
        self.capture(self.b, token=3)
        self.assertEqual(
            warm_scores.validate_pair(self.a, self.b, 2, 1),
            [[0, 0, 31], [1, 0, 155], [2, 0, 155]],
        )

    def test_seed_identity(self):
        prompts = [[3] * 5000]
        control = warm_seed.manifest("a" * 64, prompts)
        (self.a / "seed.json").write_text(json.dumps({"identity": control}))

        def replay(identity):
            return warm_seed.resume(
                self.a, identity, prompts, lambda p, r, *_: p + r, lambda *_: 591
            )

        self.assertEqual(len(replay(control)[0]), 5032)
        for other in (
            warm_seed.manifest("b" * 64, prompts),
            warm_seed.manifest("a" * 64, [[4] * 5000]),
        ):
            with self.assertRaises(ValueError):
                replay(other)

    def test_seed_comparison(self):
        ref = {"input_sha": "abc", "cached": 1024, "match": True}
        warm_seed.verify([ref], [ref])
        for change in (
            {"cached": 0},
            {"cached": 512},
            {"input_sha": "def"},
            {"match": False},
        ):
            with self.assertRaises(ValueError):
                warm_seed.verify([{**ref, **change}], [ref])
