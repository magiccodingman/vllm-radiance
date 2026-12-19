import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/bin"))
from run_betterbench_receipted import Receipts, summarize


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
