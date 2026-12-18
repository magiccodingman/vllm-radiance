"""Exercise the exact renderer insertion without loading a model."""
from types import SimpleNamespace
from unittest import TestCase, main
from textwrap import dedent
from install_required import BODY, patch


class RequiredTest(TestCase):
    def test_request_scope(self):
        original = [{"role": "user", "content": "action"}]
        for choice, enabled, tools, native, parallel, expected in [
            ("required", True, [1], False, True, "one or more"),
            ("required", True, [1], False, False, "exactly one"),
            ("required", False, [1], False, True, None),
            ("required", True, [], False, True, None),
            ("required", True, [1], True, True, None),
            ("auto", True, [1], False, True, None),
            ("none", True, [1], False, True, None),
            ({"type": "function"}, True, [1], False, True, None),
        ]:
            with self.subTest(choice=choice, enabled=enabled, native=native):
                scope = dict(_radiance_required=enabled, tools=tools,
                             params=SimpleNamespace(tool_choice=choice, parallel_tool_calls=parallel),
                             tokenizer_cls=SimpleNamespace(apply_chat_template=None),
                             supports_kw=lambda *args, **kwargs: native, conversation=original)
                exec(dedent(BODY), scope)
                result = scope["conversation"]
                if expected:
                    self.assertIn(expected, result[0]["content"])
                    self.assertEqual(result[0]["role"], "system")
                    self.assertEqual(result[1:], original)
                else:
                    self.assertIs(result, original)
                self.assertEqual(len(original), 1)

    def test_source_drift(self):
        with self.assertRaises(ValueError):
            patch(b"changed")


if __name__ == "__main__":
    main()
