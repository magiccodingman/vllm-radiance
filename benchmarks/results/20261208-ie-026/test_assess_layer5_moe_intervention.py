"""Single-projection receipts must match the frozen waveform in order."""

import json
from pathlib import Path
import tempfile
import unittest

from assess_layer3_4_handoff import verify_moe_readback
from dense_layer2_moe_capture import ROWS


class ScopedReadbackTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.run = Path(scratch.name)
        root = self.run / "observations"
        root.mkdir()
        sites = [{
            "site": site,
            "weight_sha256": site,
            "full_intervention_plan": [
                {"rows": rows, "start": rows - 2164, "updates": [[0, 0, 1, 2]],
                 "gate_sha256": str(rows), "expected_gate_sha256": str(rows + 1)}
                for rows in (2164, 2292)
            ],
        } for site in ("router", "shared-down_proj")]
        (root / "layer5-moe-projection-plan-rank-0.json").write_text(
            json.dumps({"rank": 0, "sites": sites}))
        self.receipt = root / "layer5-moe-projection-intervention-rank-0.jsonl"
        self.rows = [
            dict(rank=0, rows=rows, start=rows - 2164, stage="router", updated_words=1,
                 weight_sha256="router", stock_output_sha256=str(rows),
                 canonical_output_sha256=str(rows + 1))
            for rows in ROWS if rows != 2168
        ]

    def verify(self, rows):
        self.receipt.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return verify_moe_readback(self.run, 0, ROWS, dense=True, layer=5, selected_site="router")

    def test_exact_scoped_receipts(self):
        self.assertEqual(self.verify(self.rows), self.rows)

    def test_reordered_wave_rejected(self):
        with self.assertRaisesRegex(ValueError, "readback differs"):
            self.verify(list(reversed(self.rows)))

    def test_extra_site_rejected(self):
        with self.assertRaisesRegex(ValueError, "readback differs"):
            self.verify(self.rows + [dict(self.rows[-1], stage="shared-down_proj")])
