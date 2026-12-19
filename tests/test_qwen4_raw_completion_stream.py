import io
import json
import re
import unittest

from benchmarks.bin.run_qwen4_retrieval_gate import checked_choice, collect_stream


class RawCompletionStreamTest(unittest.TestCase):
    def test_code_constraint_does_not_select_the_answer(self):
        from benchmarks.bin.run_qwen4_retrieval_gate import CODE_PATTERN, code_matches
        expected = "ANCHOR-38172"
        for code in (expected, "GARNET-02467", "MAGNOLIA-93857", "UNKNOWN-00000"):
            self.assertIsNotNone(re.fullmatch(CODE_PATTERN, code))
            self.assertEqual(code_matches(code, expected, "stop"), code == expected)
        self.assertFalse(code_matches(expected, expected, "length"))
        for extra in (" ", ".", "\n", " explanation"):
            self.assertFalse(code_matches(expected + extra, expected, "stop"))

    def test_regex_keeps_plain_prompt_and_legacy_both(self):
        from contextlib import redirect_stdout
        from unittest.mock import patch
        from benchmarks.bin import run_qwen4_retrieval_gate as gate

        def payloads(mode):
            sent = []

            def respond(request, timeout):
                body = json.loads(request.data)
                if request.full_url.endswith("/tokenize"):
                    count = 130048 if "record struct" in body["prompt"] else 1
                    return io.BytesIO(json.dumps({"tokens": [len(body["prompt"])] * count}).encode())
                body.pop("cache_salt")
                sent.append(body)
                text = '{"code":"ANCHOR-38172"}' if "json" in body.get("structured_outputs", {}) else "ANCHOR-38172"
                response = {"choices": [{"text": text, "token_ids": [1], "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 8192, "completion_tokens": 1}}
                return io.BytesIO(json.dumps(response).encode())

            argv = ["gate", "--base-url", "http://localhost", "--model", "test",
                    "--length", "8192", "--mode", mode]
            with patch("sys.argv", argv), patch.object(gate, "urlopen", respond), redirect_stdout(io.StringIO()):
                self.assertEqual(gate.main(), 0)
            return sent

        plain, structured = payloads("both")
        constrained, = payloads("regex")
        self.assertIn("json", structured["structured_outputs"])
        self.assertEqual(constrained.pop("structured_outputs"), {"regex": gate.CODE_PATTERN})
        self.assertEqual(plain, constrained)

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

    def test_rejects_spliced_or_invalid_streams(self):
        first = {"index": 0, "text": "ANCHOR-", "token_ids": [1]}
        last = {"index": 0, "text": "38172", "token_ids": [2], "finish_reason": "stop"}
        for chunks in (
            [[first], [dict(last, index=1)]],
            [[first, last]],
            [[dict(first, finish_reason="stop")], [last]],
            [[dict(first, finish_reason="stop")], [dict(last, finish_reason=None)]],
            [[first], [dict(last, token_ids=[True])]],
            [[first], [dict(last, token_ids=[-1])]],
        ):
            events = [{"choices": choices} for choices in chunks]
            events.append({"choices": [], "usage": {"completion_tokens": 2}})
            wire = b"".join(b"data: " + json.dumps(row).encode() + b"\n\n" for row in events)
            with self.subTest(chunks=chunks), self.assertRaises(ValueError):
                collect_stream(io.BytesIO(wire + b"data: [DONE]\n\n"))

    def test_single_response_ownership(self):
        choice = {"index": 0, "token_ids": [1]}
        usage = {"completion_tokens": 1}
        self.assertIs(checked_choice({"choices": [choice], "usage": usage}), choice)
        for choices in ([], [choice, choice], [dict(choice, index=1)], [dict(choice, token_ids=[False])]):
            with self.subTest(choices=choices), self.assertRaises(ValueError):
                checked_choice({"choices": choices, "usage": usage})

    def test_chat_uses_visible_content_only(self):
        events = [
            {"choices": [{"delta": {"reasoning": "wrong"}, "token_ids": [1]}]},
            {"choices": [{"delta": {"content": "right"}, "token_ids": [2],
                          "finish_reason": "stop"}]},
            {"choices": [], "usage": {"completion_tokens": 2, "prompt_tokens": 8200}},
        ]
        wire = b"".join(b"data: " + json.dumps(row).encode() + b"\n\n" for row in events)
        response = collect_stream(io.BytesIO(wire + b"data: [DONE]\n\n"), chat=True)
        self.assertEqual(response["choices"][0]["text"], "right")
        self.assertEqual(response["choices"][0]["token_ids"], [1, 2])


class AssistantBodyTest(unittest.TestCase):
    def body(self, prompt, generated):
        from benchmarks.bin.qwen4_completion import assistant_body_ids
        return assistant_body_ids(prompt, generated, opener=10, closer=11)

    def test_capped_thinking_preserves_missing_closer(self):
        for prompt in ([7, 10], [[7, 10]]):
            generated = [20, 21]
            self.assertEqual(self.body(prompt, generated), [10, 20, 21])
            self.assertEqual(generated, [20, 21])
            self.assertEqual(self.body(prompt, []), [10])

    def test_complete_empty_and_disabled_thinking(self):
        self.assertEqual(self.body([[10]], [20, 11, 30]), [10, 20, 11, 30])
        self.assertEqual(self.body([[10]], [11, 30]), [10, 11, 30])
        self.assertEqual(self.body([[10, 11]], [30]), [30])
        self.assertEqual(self.body([10], [10, 11, 30]), [10, 11, 30])
        self.assertEqual(self.body([10, 11, 7], [30]), [30])

    def test_refuse_ambiguous_owner(self):
        for prompt in ([], [[]], [[10], [11]], [1, [10]], [[[10]]]):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                self.body(prompt, [20])
        with self.assertRaises(ValueError):
            self.body([10], [[20]])

    def test_only_incomplete_thinking_at_length_is_a_cutoff(self):
        from unittest.mock import Mock
        from benchmarks.bin.qwen4_completion import parse_completion
        tokenizer = Mock()
        tokenizer.tokenize_segment.side_effect = lambda tag, **kw: [10 if tag == "<think>" else 11]
        protocol = Mock()
        protocol.parse_assistant_response_ids.side_effect = ValueError("invalid block")
        choice = {"finish_reason": "length", "token_ids": [20]}
        self.assertIsNone(parse_completion([[10]], choice, tokenizer=tokenizer, protocol=protocol))
        protocol.parse_assistant_response_ids.assert_not_called()
        for finish, ids in (("stop", [20]), ("length", [11, 30])):
            with self.assertRaisesRegex(ValueError, "invalid block"):
                parse_completion([[10]], {"finish_reason": finish, "token_ids": ids},
                                 tokenizer=tokenizer, protocol=protocol)
