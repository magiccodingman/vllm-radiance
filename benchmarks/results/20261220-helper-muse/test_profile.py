import unittest
from profile import render


class Profile(unittest.TestCase):
    def test_supported_block_lengths(self):
        for n in (0, 1, 3, 7, 15):
            self.assertIn(f"num-speculative-tokens: {n}\n", render(width=n))
        for n in (-1, 2, 5, 11, 16, 31):
            with self.assertRaises(ValueError):
                render(width=n)

    def test_preserved_control(self):
        cfg=render()
        for setting in ('tp-wire: "exact"', 'kv-cache-dtype: "i8"', "max-model-len: 262144",
                        "num-speculative-tokens: 15", "checkpoint-slots: 32"):
            self.assertIn(setting, cfg)


class Behavior(unittest.TestCase):
    def test_single_tool_only(self):
        from panel import valid_tool
        call = dict(function=dict(name="get_weather", arguments='{"city":"Paris"}'))
        self.assertTrue(valid_tool(dict(tool_calls=[call]), "Paris"))
        for msg in (dict(tool_calls=[call, call]), dict(tool_calls=[call], content="<|tool"),
                    dict(tool_calls=[]), dict(tool_calls=[dict(function=dict(
                        name="get_weather", arguments="no JSON"))])):
            self.assertFalse(valid_tool(msg, "Paris"))
        self.assertFalse(valid_tool(dict(tool_calls=[call]), "Tokyo"))

    def test_needle_is_unique(self):
        from panel import make_log
        self.assertEqual(make_log(100).count("RX-4709"), 1)
