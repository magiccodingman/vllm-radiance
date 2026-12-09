"""Trace admission cannot pass without all archived wire fields and worker steps."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/results/20261208-ie-026"))

from assess_flashnext_host_dispatch import ARCHIVED, assess


class FlashNextHostDispatchGateTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "target").mkdir()
        (self.root / "target/image-id.txt").write_text("synthetic")
        (self.root / "trace").mkdir()
        wires = [dict(fixture=name, wire_passed=True, equal=dict.fromkeys(fields, True))
                 for name, fields in ARCHIVED.items()]
        (self.root / "flash-next-wires.jsonl").write_text("\n".join(map(json.dumps, wires)))
        self.tagged = self.root / "flash-next-archived-trace.json"
        self.tagged.write_text(json.dumps(wires[-1]))
        for rank in (0, 1):
            for step, slots in enumerate((65, 1, 1)):
                path = self.root / "trace" / f"host-rank{rank}-step{step}.json"
                path.write_text(json.dumps(dict(rank=rank, step=step, scheduled_tokens=slots,
                    host_events=2, top_level=["aten::add"], scope="CPU operators")))
                path.chmod(0o600)

    def test_all_fields_and_steps_pass(self):
        self.assertEqual(len(assess(self.root)["records"]), 6)

    def test_missing_worker_step_fails(self):
        (self.root / "trace/host-rank1-step2.json").unlink()
        with self.assertRaisesRegex(ValueError, "all worker steps"):
            assess(self.root)

    def test_missing_tagged_logprobs_fails(self):
        wire = json.loads(self.tagged.read_bytes())
        del wire["equal"]["logprobs"]
        self.tagged.write_text(json.dumps(wire))
        with self.assertRaisesRegex(ValueError, "frozen"):
            assess(self.root)


    def test_first_decode_requires_exactly_two_decode_traces(self):
        for rank in (0, 1):
            for step in (0, 2):
                (self.root / "trace" / f"host-rank{rank}-step{step}.json").unlink()
        result = assess(self.root, first_decode=True)
        self.assertEqual([(r["rank"], r["step"]) for r in result["records"]], [(0, 1), (1, 1)])
        with self.assertRaisesRegex(ValueError, "all worker steps"):
            assess(self.root)

    def test_legacy_admission_rejects_mixed_observers(self):
        paths = sorted((self.root / "trace").glob("*.json"))
        for path in paths:
            record = json.loads(path.read_bytes())
            path.write_text(json.dumps(dict(record, observer="legacy-cpu")))
        self.assertEqual(len(assess(self.root, observer="legacy-cpu")["records"]), 6)
        path = paths[-1]
        record = json.loads(path.read_bytes())
        path.write_text(json.dumps(dict(record, observer="kineto-cpu")))
        with self.assertRaisesRegex(ValueError, "inventory invalid"):
            assess(self.root, observer="legacy-cpu")

    def test_first_prefill_requires_both_prefill_receipts_and_no_decode(self):
        with self.assertRaisesRegex(ValueError, "all worker steps"):
            assess(self.root, first_prefill=True)
        for rank in (0, 1):
            for step in (1, 2):
                (self.root / "trace" / f"host-rank{rank}-step{step}.json").unlink()
        result = assess(self.root, first_prefill=True)
        self.assertEqual([(r["rank"], r["scheduled_tokens"]) for r in result["records"]],
                         [(0, 65), (1, 65)])
        with self.assertRaisesRegex(ValueError, "all worker steps"):
            assess(self.root, first_decode=True)

    def test_path_requires_paired_forward_completion(self):
        from assess_flashnext_host_dispatch import assess_path

        for rank in (0, 1):
            for phase in ("entered", "returned"):
                path = self.root / "trace" / f"path-rank{rank}-step0-{phase}.json"
                row = dict(rank=rank, step=0, phase=phase, mode="PIECEWISE",
                           unpadded=65, padded=72, ubatched=False)
                path.write_text(json.dumps(row))
                path.chmod(0o600)
        self.assertEqual([row["mode"] for row in assess_path(self.root)["paths"]],
                         ["PIECEWISE", "PIECEWISE"])
        path.unlink()
        with self.assertRaisesRegex(ValueError, "missing or duplicated"):
            assess_path(self.root)

    def test_path_staging_rejects_changed_worker_source(self):
        from stage_flashnext_path_receipt import stage

        with self.assertRaisesRegex(ValueError, "worker source fingerprint changed"):
            stage("def execute_model(): pass\n")
