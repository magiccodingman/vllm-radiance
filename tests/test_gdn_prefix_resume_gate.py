"""Exercise the live GDN gate's acceptance criteria without a serving process."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/bin"))
import check_gdn_prefix_resume_live as gate


class GDNGateTests(unittest.TestCase):
    def run_case(self, *, cached=32, primer_size=33, steps=1, oversized=0,
                 resumed_ids=(3, 4), base_url="http://unused", cutoff=None, telemetry=True):
        block = 16
        budget = 64
        prompt = list(range(75))
        requests = []

        def request(method, url, payload, timeout):
            self.assertEqual(method, "POST")
            if url == "http://unused/tokenize":
                return {"tokens": prompt}
            self.assertEqual(url, "http://unused/v1/completions")
            requests.append(payload)
            index = len(requests) - 1
            ids = ([3, 4], [3], list(resumed_ids))[index]
            return {
                "choices": [{"token_ids": ids, "text": "same", "finish_reason": "length"}],
                "usage": {
                    "prompt_tokens": (75, primer_size, 75)[index],
                    "prompt_tokens_details": ({"cached_tokens": (0, 0, cached)[index]}
                                              if telemetry else None),
                },
            }

        bucket = 31 if cutoff is None else cutoff
        before = {bucket: 4, budget: 5, float("inf"): 5}
        after = {bucket: 6, budget: 7 + steps, float("inf"): 7 + steps + oversized}
        with patch.object(gate, "request_json", side_effect=request), patch.object(
            gate, "iteration_buckets", side_effect=[before, after]
        ):
            result = gate.run_case(base_url, "test", "fixture", block, budget, cutoff)
        self.assertEqual(requests[1]["prompt"], prompt[:33])
        self.assertEqual(requests[2]["prompt"], prompt)
        self.assertEqual(requests[1]["cache_salt"], requests[2]["cache_salt"])
        self.assertNotEqual(requests[0]["cache_salt"], requests[2]["cache_salt"])
        return result

    def test_tokenization_is_bounded_by_measured_token_density(self):
        sentence = "bounded text "
        repetitions = []

        def post(path, payload):
            self.assertEqual(path, "/tokenize")
            count = len(payload["prompt"]) // len(sentence)
            repetitions.append(count)
            return {"tokens": list(range(12 * count))}

        self.assertEqual(gate.tokenize_fixture(post, sentence, 8459), list(range(8459)))
        self.assertEqual(repetitions, [32, 707])

    def test_accepts_exact_multi_block_resume(self):
        self.assertTrue(self.run_case()["passed"])

    def test_accepts_openai_base_url(self):
        self.assertTrue(self.run_case(base_url="http://unused/v1/")["passed"])

    def test_accepts_stronger_installed_cutoff(self):
        self.assertTrue(self.run_case(cutoff=32)["passed"])

    def test_rejects_histogram_cutoff_that_cannot_prove_geometry(self):
        for cutoff in (30, 43):
            with self.subTest(cutoff=cutoff), self.assertRaisesRegex(ValueError, "multi-block"):
                self.run_case(cutoff=cutoff)

    def test_diagnoses_missing_cache_telemetry(self):
        result = self.run_case(telemetry=False)
        self.assertFalse(result["resumed"]["cache_telemetry_present"])
        self.assertFalse(result["passed"])

    def test_rejects_false_positive_evidence(self):
        for case in (
            {"cached": 16},
            {"primer_size": 32},
            {"steps": 0},
            {"steps": 2},
            {"oversized": 1},
            {"resumed_ids": (3, 5)},
        ):
            with self.subTest(case=case):
                self.assertFalse(self.run_case(**case)["passed"])


class ScheduledStepsTest(unittest.TestCase):
    def test_requires_unsplit_resume_and_complete_serial_records(self):
        from check_gdn_prefix_resume_live_steps import scheduled_steps

        def lines(tokens):
            return [f"Iteration({i}): 1 context requests, {n} context tokens, "
                    "0 generation requests, 0 generation tokens" for i, n in enumerate(tokens)]

        valid = lines([32, 43, 33, 43])
        self.assertEqual(scheduled_steps(valid, 16, 64, 1)[0]["resumed"],
                         [{"index": 3, "tokens": 43}])
        for bad in (lines([32, 43, 33, 32, 11]), valid[:-1], valid + lines([1]),
                    [valid[0], *valid[2:]], lines([75, 33, 43]),
                    [valid[0].replace("1 context", "2 context"), *valid[1:]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                scheduled_steps(bad, 16, 64, 1)
