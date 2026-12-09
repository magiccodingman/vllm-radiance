from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).parents[1] / "native" / "stock_order"))
from assess_mtp_token_wire import analyze


def arm(ids, top):
    row = {"ids": ids, "top": top, "chosen": [-0.1] * len(ids)}
    return {"fixture": {"initial": row, "repeat": row}}


class MTPTokenWireTests(unittest.TestCase):
    def test_first_difference_keeps_same_prefix(self):
        target = arm([11, 12], [{"11": -0.1}, {"12": -0.5, "13": -0.7}])
        mtp = arm([11, 13], [{"11": -0.1}, {"12": -0.8, "13": -0.45}])
        result = analyze(target, mtp)["fixture"]
        self.assertEqual(result["first_difference_index"], 1)
        self.assertAlmostEqual(result["target_top2_margin"], 0.2)
        self.assertAlmostEqual(result["max_shared_logprob_diff"], 0.3)
        self.assertTrue(result["mtp_full_repeat"])
        self.assertIsNone(analyze(target, target)["fixture"]["first_difference_index"])

    def test_reject_misaligned_score_shape(self):
        target = arm([11, 12], [{"11": -0.1}, {"12": -0.2}])
        mtp = arm([11, 13], [{"11": -0.1}])
        with self.assertRaisesRegex(ValueError, "score rows"):
            analyze(target, mtp)


if __name__ == "__main__":
    unittest.main()
