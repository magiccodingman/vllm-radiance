"""Exercise GDN localization and assure observer evidence fails closed."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from assess_layer5_gdn_history import SCHEDULE, STAGES, assess


def record(rank, rows, stage, changed=False):
    history = [{"start": start, "stop": min(start + 64, 2164),
                "sha256": ("1" if changed and start == 64 else "0") * 64}
               for start in range(0, 2164, 64)]
    return dict(rank=rank, rows=rows, stage=stage, layer=5,
                dtype="torch.bfloat16", row_shape=[1], history=history)


class GDNHistoryTest(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.run, self.reference = (Path(scratch.name) / name for name in ("run", "reference"))
        for root in (self.run, self.reference):
            for arm in ("solo", "grouped"):
                (root / arm).mkdir(parents=True)
                for index in range(3):
                    (root / arm / f"{index}.json").write_text("{}")

    def traces(self, root, name):
        rank = int(name.removesuffix(".jsonl")[-1])
        data = []
        for wave, (rows, _) in enumerate(SCHEDULE):
            if name.startswith("mixed-boundary-"):
                data.extend([record(rank, rows, "attention-input")]
                            + [dict(rank=rank, rows=rows, stage="other")] * 279)
            else:
                data.extend(record(rank, rows, stage, wave >= 4 and stage in STAGES[1:])
                            for stage in STAGES if (rows, stage) != (2168, "post-conv"))
        return data

    def test_first_mismatch_follows_exact_input(self):
        with patch("assess_layer5_gdn_history.read_lines", self.traces):
            report = assess(self.run, self.reference)
        self.assertEqual(report["exact_probe_off_wires"], 6)
        for rank in report["ranks"]:
            self.assertIsNone(rank["waves"][3]["first_difference"])
            self.assertEqual(rank["waves"][3]["unobserved"], ("post-conv",))
            self.assertEqual(rank["waves"][4]["first_difference"], "qkvz")
            self.assertEqual(rank["waves"][5]["changes"]["input"], 0)

    def test_changed_wire_rejected(self):
        (self.run / "grouped/2.json").write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError, "changed the probe-off wire"):
            assess(self.run, self.reference)

    def test_missing_stage_rejected(self):
        def missing(root, name):
            rows = self.traces(root, name)
            return rows[:-1] if name.startswith("layer5-mixed") else rows

        with patch("assess_layer5_gdn_history.read_lines", missing):
            with self.assertRaisesRegex(ValueError, "tap order"):
                assess(self.run, self.reference)
