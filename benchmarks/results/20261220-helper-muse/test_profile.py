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

    def test_native_switch(self):
        self.assertIn("draft-short-from: 3", render(width=15, short_from=3))
        self.assertNotIn("draft-short-from", render())
        for invalid in (dict(width=3), dict(slots=2), dict(window="adaptive")):
            with self.assertRaises(ValueError):
                render(short_from=3, **invalid)

    def test_reject_unsafe_turn(self):
        from panel import exact_call
        def check(args='{"n":1}', count=1, finish="tool_calls", content=""):
            call = dict(type="function", id="test", function=dict(name="read", arguments=args))
            return exact_call(dict(finish_reason=finish, message=dict(content=content, tool_calls=[call]*count)),
                              "read", dict(n=1))
        self.assertTrue(check())
        self.assertFalse(check(count=2))
        self.assertFalse(check(content="<|message|>"))
        self.assertFalse(check(finish="length"))
        for bad in ('{"n":true}', '{"n":0,"n":1}', '{"n":1,"extra":1}', 'null', '[]', '{'):
            self.assertFalse(check(bad))

    def test_balanced_matches_measured_arm(self):
        import json
        from pathlib import Path
        folder = Path(__file__).parent
        arm = json.loads((folder / "combined.json").read_text())["arms"][1]
        self.assertEqual(arm["bits"], 8)
        self.assertEqual(render(tp=arm["tp"], **arm["options"]), arm["config"])
        self.assertEqual((folder / "iq8-balanced.yaml").read_text(), arm["config"])
