import io
import json
import unittest

from benchmarks.bin.run_qwen4_retrieval_gate import collect_stream


class RawCompletionStreamTest(unittest.TestCase):
    def stream(self, *, done=True, total=3, finish="stop"):
        events = [
            {"choices": [{"text": '{"code":', "token_ids": [1, 2]}]},
            {"choices": [{"text": '"ANCHOR-38172"}', "token_ids": [3], "finish_reason": finish}]},
            {"choices": [], "usage": {"completion_tokens": total, "prompt_tokens": 8192}},
        ]
        wire = b"".join(b"data: " + json.dumps(row).encode() + b"\n\n" for row in events)
        if done:
            wire += b"data: [DONE]\n\n"
        return io.BytesIO(wire)

    def test_joins_text_and_token_ids(self):
        response = collect_stream(self.stream())
        choice, = response["choices"]
        self.assertEqual(json.loads(choice["text"]), {"code": "ANCHOR-38172"})
        self.assertEqual(choice["token_ids"], [1, 2, 3])
        self.assertEqual(choice["finish_reason"], "stop")

    def test_rejects_incomplete_receipts(self):
        for options in ({"done": False}, {"total": 4}, {"finish": None}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                collect_stream(self.stream(**options))
