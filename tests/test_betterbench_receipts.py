import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/bin"))
from run_betterbench_receipted import Receipts, measured_outcomes, summarize


class BetterBenchReceiptsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "journal"
        self.journal = Receipts(self.root)
        self.journal.write("run.start", {"schema": 1})

    def test_partial_request_and_stage_are_visible_without_final_result(self):
        async def request(*_args, **_kwargs):
            return SimpleNamespace(ok=True, prompt_tokens=5, completion_tokens=3,
                                   ttft_ms=2, decode_tps=100)

        asyncio.run(self.journal.observe_requests(request)("private request body", prompt_id="case"))
        self.journal.write("single_stream.start", {"offset_ns": 1})
        stats = summarize(self.root)
        self.assertEqual(stats["status"], "incomplete")
        self.assertEqual(stats["requests"], {"ok": 1})
        self.assertEqual(stats["stages"]["single_stream"]["status"], "start")
        self.assertNotIn("private request body", (self.root / "request-000001.json").read_text())

    def test_stage_failure_propagates_and_records_only_type(self):
        async def failure():
            raise ValueError("private response body")

        with self.assertRaises(ValueError):
            asyncio.run(self.journal.observe("single_stream", failure)())
        self.assertEqual(summarize(self.root)["stages"]["single_stream"]["status"], "failure")
        self.assertNotIn("private response body", (self.root / "single_stream.failure.json").read_text())

    def test_duplicate_and_corrupt_records_rejected(self):
        path = self.root / "run.start.json"
        with self.assertRaises(FileExistsError):
            self.journal.write("run.start", {"schema": 2})
        envelope = json.loads(path.read_text())
        envelope["record"]["schema"] = 2
        path.write_text(json.dumps(envelope))
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            summarize(self.root)

    def test_parallel_text_receipts_are_chunk_independent_and_private(self):
        from hashlib import sha256
        from run_betterbench_receipted import observe_delta

        delta = observe_delta(lambda item: item.get("content", ""))

        async def request(endpoint, model, messages, *, prompt_id):
            parts = ["secret", " answer"] if prompt_id == "a" else ["secret answer"]
            for part in parts:
                self.assertEqual(await asyncio.to_thread(delta, {"content": part}), part)
            await asyncio.to_thread(delta, {"reasoning": "private " + prompt_id})
            return SimpleNamespace(ok=True, prompt_tokens=5, completion_tokens=3,
                                   ttft_ms=2, decode_tps=100, finish_reason="stop")

        async def run():
            call = self.journal.observe_requests(request, fingerprints=True)
            await asyncio.gather(*(call("url", "model", [{"content": "private prompt"}],
                                        prompt_id=key) for key in ("a", "b")))

        asyncio.run(run())
        for key, path in zip(("a", "b"), sorted(self.root.glob("request-*.json")), strict=True):
            raw = path.read_text()
            self.assertNotIn("private", raw)
            self.assertNotIn("secret", raw)
            row = json.loads(raw)["record"]
            self.assertEqual(row["finish_reason"], "stop")
            self.assertEqual(row["text_sha256"], {
                "content": sha256(b"secret answer").hexdigest(),
                "reasoning": sha256(("private " + key).encode()).hexdigest(),
            })

    def test_success_without_text_evidence_rejected_in_diagnostic_mode(self):
        async def request():
            return SimpleNamespace(ok=True)

        with self.assertRaisesRegex(ValueError, "missing BetterBench"):
            asyncio.run(self.journal.observe_requests(request, fingerprints=True)())

    def measured_fixture(self, *, fingerprints=True, ok=2):
        sample = dict(category="chat", prompt_id="a", completion_tokens=8,
                      finish_reason="length", ttft_ms=2.1, ok=True)
        for i, (ttft, key, finish) in enumerate([
            (1.0, "content", "stop"),  # warmup
            (2.1, "reasoning_content", "length"),
            (3.2, "content", "stop"),
            (4.3, "content", "length"),
        ]):
            row = dict(sample, ttft_ms=ttft, finish_reason=finish)
            if fingerprints:
                row["text_sha256"] = {key: "a" * 64}
            self.journal.write(f"request-{i}", row)
        self.journal.write("single_stream.result", {"result": {"chat": [sample]}})
        self.journal.write("concurrency_sweep.result", {"result": [
            dict(level=2, requests=2, ok=ok, ttft_ms=[4.3, 3.2])
        ]})
        self.journal.write("run.complete", {})

    def test_outcomes_separate_transport_and_content(self):
        self.measured_fixture()
        self.assertEqual(summarize(self.root)["requests"], {"ok": 4})
        self.assertEqual(measured_outcomes(self.root), {
            "single_stream": {"chat": {"reasoning_only_length": 1}},
            "concurrency_sweep": {"2": {"content_length": 1, "content_stop": 1}},
        })

    def test_outcomes_reject_duplicate_timing(self):
        self.measured_fixture()
        self.journal.write("request-duplicate", {"ttft_ms": 3.2})
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            measured_outcomes(self.root)

    def test_outcomes_require_fingerprints(self):
        self.measured_fixture(fingerprints=False)
        with self.assertRaisesRegex(ValueError, "fingerprinted"):
            measured_outcomes(self.root)

    def test_outcomes_reject_partial_concurrency(self):
        self.measured_fixture(ok=1)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            measured_outcomes(self.root)
