import io
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks.bin import run_serving_capacity as runner


def row(offset, first, last):
    return {"submitted_s": offset, "chunks": [(first, 1), (last, 1)]}


class CapacityClockTest(unittest.TestCase):
    def test_queue_and_touching_boundaries(self):
        self.assertEqual(runner.stream_overlap([row(0, 1, 5), row(4, 1, 5)]), {1: 8})
        self.assertEqual(runner.stream_overlap([row(0, 1, 5), row(0, 9, 10)]), {1: 5})

    def test_overlap_and_instantaneous_chunk(self):
        rows = [row(0, 1, 5), row(1, 2, 5), row(2, 2, 2)]
        self.assertEqual(runner.stream_overlap(rows), {1: 3, 2: 2})
        self.assertIsNone(runner.stream_overlap(rows + [{"error": "timeout"}]))

    def test_worker_uses_shared_origin_and_local_ttft(self):
        args = SimpleNamespace(endpoint="http://localhost", model="fixture",
                               output_tokens=2, salt="test", request_timeout=5)
        wire = io.BytesIO(
            b'data: {"choices":[{"token_ids":[1]}]}\n'
            b'data: {"choices":[{"token_ids":[2],"finish_reason":"length"}],'
            b'"usage":{"prompt_tokens":1,"completion_tokens":2}}\n'
            b'data: [DONE]\n')
        with patch.object(runner, "post", return_value=wire), patch.object(
                runner.time, "monotonic", side_effect=[103, 105, 106]):
            result = runner.measure(args, 0, [9], Barrier(1), [100])
        self.assertEqual(result["submitted_s"], 3)
        self.assertEqual(result["ttft_s"], 2)
        self.assertEqual(result["chunks"], [(2, 1), (3, 1)])

    def test_optional_kv_gauge(self):
        self.assertIsNone(runner.kv_fraction("vllm:num_requests_running 1"))
        self.assertEqual(runner.kv_fraction("vllm:kv_cache_usage_perc 0"), 0)
        self.assertEqual(runner.kv_fraction(
            'vllm:kv_cache_usage_perc{engine="0"} 0.3\nvllm:kv_cache_usage_perc{engine="1"} 0.9'), 0.9)
        with self.assertRaises(ValueError):
            runner.kv_fraction("vllm:kv_cache_usage_perc NaN")

    def test_prefix_requires_the_declared_hit(self):
        args = SimpleNamespace(endpoint="http://localhost", model="fixture",
                               output_tokens=1, salt="test", request_timeout=5)
        for expected, success in ((0, False), (1, True), (2, False)):
            args.expected_cached_tokens = expected
            wire = io.BytesIO(
                b'data: {"choices":[{"token_ids":[1],"finish_reason":"length"}],'
                b'"usage":{"prompt_tokens":3,"completion_tokens":1,'
                b'"prompt_tokens_details":{"cached_tokens":1}}}\n'
                b'data: [DONE]\n')
            with patch.object(runner, "post", return_value=wire):
                row = runner.measure(args, 0, [8, 9, 10], Barrier(1), [0])
            self.assertEqual("error" not in row, success)
