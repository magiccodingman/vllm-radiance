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

    def test_text_and_vision_are_separate(self):
        self.assertIn("mm-max-patches: 0", render(patches=0))
        self.assertIn('vision-tower-placement: "ram"', render(tower="ram"))
        with self.assertRaises(ValueError):
            render(patches=0, tower="ram")

    def test_active_does_not_imply_output_overlap(self):
        from summary import summarize
        r = dict(usage=dict(completion_tokens=2, prompt_tokens_details=dict(cached_tokens=5)))
        wave = dict(name="sample", rows=[dict(r, first=t, end=t+2) for t in (0, 1, 2)],
                    peak={"vllm:num_requests_running": 3}, delta={"vllm:prefix_cache_hits_total": 15},
                    ttft=dict(p95=2), decode=dict(p50=1), wall=4, overlap=0)
        self.assertEqual(summarize(wave)["streams"], 2)
        self.assertTrue(summarize(wave)["cache_verified"])
        wave["delta"].clear()
        self.assertFalse(summarize(wave)["cache_verified"])
