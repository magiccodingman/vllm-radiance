"""CPU checks for live HC-up shadow admission, adapter location and readback."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import unittest
from tempfile import TemporaryDirectory
from assess_hc_up_partitioned_shadow import assess
from unittest.mock import patch

from hc_up_partitioned_shadow import WEIGHTS, compare_packed_focal, select_plan, shadow
from stage_hc_up_partitioned_shadow import ANCHOR, HOOK, stage


class ShadowTest(unittest.TestCase):
    def test_panel_requires_held_geometry_and_cross_rank_exactness(self):
        site = "layer1-mlp"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for rank in (0, 1):
                for i, rows in enumerate([2164] * 3 + [2292] * 2):
                    path = root / f"hc-up-partitioned-shadow-{site}-rank{rank}-{i}.json"
                    record = dict(site=site, rank=rank, rows=rows, focal_span=2164, focal_start=rows-2164,
                                  weight_sha256=WEIGHTS[site], candidate_focal_sha256="a"*64,
                                  packed_input_sha256="1"*64, focal_input_sha256="f"*64, stock_packed_gate_sha256="2"*64,
                                  stock_focal_gate_sha256="3"*64, historical_repaired_focal_sha256="b"*64)
                    path.write_text(json.dumps(record))
            panel = assess(root, site)
            self.assertEqual(panel["candidate_focal_sha256"], "a"*64)
            self.assertFalse(any(panel["observations"][0]["historical_repair_agreement"]))
            path.write_text(json.dumps(dict(record, candidate_focal_sha256="c"*64)))
            with self.assertRaisesRegex(ValueError, "differs"):
                assess(root, site)
            path.unlink()
            with self.assertRaisesRegex(ValueError, "missing"):
                assess(root, site)

    def test_weight_allowlist_matches_both_screened_ranks(self):
        receipt = Path(__file__).with_name("a12-hcup-certified-family-screen.json")
        records = json.loads(receipt.read_text())["sites"]
        expected = {(site, rank, weight) for site, weight in WEIGHTS.items() for rank in (0, 1)}
        self.assertEqual({(x["site"], x["rank"], x["weight_sha256"]) for x in records
                          if x["partitioned_exact_screen"]["exact_sample_and_invariance_passed"]}, expected)

    def test_plan_scope_and_negative_controls(self):
        site = "layer1-mlp"
        plans = [dict(rows=2164, start=0, span=2164), dict(rows=2292, start=128, span=2164)]
        receipt = dict(rank=0, weight_sha256=WEIGHTS[site], full_intervention_plan=plans)
        self.assertIs(select_plan(receipt, site, 0, 2292, 128), plans[1])
        for field, value in (("rank", 1), ("weight_sha256", "different"), ("site", "layer2-mlp")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                select_plan(dict(receipt, **{field: value}), site, 0, 2292, 128)
        with self.assertRaisesRegex(ValueError, "placement"):
            select_plan(receipt, site, 0, 2292, 0)
        stale = deepcopy(receipt)
        stale["full_intervention_plan"][0]["span"] -= 1
        with self.assertRaisesRegex(ValueError, "sealed full focal pair"):
            select_plan(stale, site, 0, 2292, 128)

    def test_packed_focal_and_tail(self):
        rows = list(range(17))
        digest = lambda values: sha256(bytes(values)).hexdigest()
        self.assertEqual(compare_packed_focal(list, rows, 3, 14, digest), digest(rows[3:]))
        def buggy_tail(values):
            result = list(values)
            if len(result) == 14:
                result[-1] ^= 1
            return result
        with self.assertRaisesRegex(ValueError, "differs"):
            compare_packed_focal(buggy_tail, rows, 3, 14, digest)

    def test_stager_requires_single_boundary_and_leaves_stock_code(self):
        source = "class H:\n    def run(self):\n        if True:\n" + ANCHOR
        result = stage(source)
        self.assertEqual(result.replace(HOOK, ""), source)
        for invalid in ("", result, source + ANCHOR):
            with self.assertRaises(ValueError):
                stage(invalid)

    def test_unscreened_site_fails_before_torch_import(self):
        with patch.dict("os.environ", RADIANCE_DIAGNOSTIC_HC_UP_SHADOW="layer4-mlp"):
            with self.assertRaisesRegex(ValueError, "unsupported"):
                shadow(4, "mlp", None, None, None, None)


if __name__ == "__main__":
    unittest.main()
