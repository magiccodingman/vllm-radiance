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
