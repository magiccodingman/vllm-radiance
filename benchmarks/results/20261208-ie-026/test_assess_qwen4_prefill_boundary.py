"""CPU regressions for mixed-request submission order and observed geometry."""

import json
import tempfile
import unittest
from pathlib import Path

from assess_qwen4_prefill_boundary import POSITIONS, STAGES, assess


class MixedGeometryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.geometry = [2164] * 4 + [2292] * 2

    def capture(self, rank, geometry, corrupt=False):
        path = self.root / f"mixed-boundary-rank-{rank}.jsonl"
        hashes = dict.fromkeys(map(str, POSITIONS[2164]), "same")
        with path.open("w") as stream:
            for wave, rows in enumerate(geometry):
                for layer in range(40):
                    for stage in STAGES:
                        mismatch = corrupt and wave == 4 and layer == 7 and stage == "mlp-input"
                        record = dict(rows=2164 if mismatch else rows, layer=layer, stage=stage,
                                      rank=rank, dtype="bf16", row_shape=[16], row_sha256=hashes)
                        print(json.dumps(record), file=stream)

    def test_grouped_submission_can_execute_at_solo_geometry(self):
        for rank in (0, 1):
            self.capture(rank, self.geometry)
        result = assess(self.root, mixed=True, require_matched_rows=2292)
        self.assertEqual(len(result), 30)
        focal = next(pair for pair in result if pair["sweep_indices"] == [0, 3])
        self.assertEqual([focal["rows"], focal["other_rows"]], [2164, 2164])
        self.assertEqual(focal["submissions"], ["solo", "grouped"])

    def test_rank_chronology_mismatch(self):
        self.capture(0, self.geometry)
        self.capture(1, [2164] * 3 + [2292, 2164, 2292])
        with self.assertRaisesRegex(ValueError, "rank geometry mismatch"):
            assess(self.root, mixed=True)

    def test_repeated_geometry_required(self):
        self.capture(0, [2164] * 4 + [2168, 2292])
        with self.assertRaisesRegex(ValueError, "fewer than two"):
            assess(self.root, mixed=True, require_matched_rows=2292)

    def test_within_sweep_geometry_drift(self):
        self.capture(0, self.geometry, corrupt=True)
        with self.assertRaisesRegex(ValueError, "within a prefill sweep"):
            assess(self.root, mixed=True)

    def test_grouped_geometry_in_solo_submission(self):
        self.capture(0, [2292] + self.geometry[1:])
        with self.assertRaisesRegex(ValueError, "solo geometry"):
            assess(self.root, mixed=True)


if __name__ == "__main__":
    unittest.main()
