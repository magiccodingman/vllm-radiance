"""Exercise admission and late submission using the interactive transport contract."""

from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261214-ie026-a14"))
import interactive_resident as session
from summarize_resident_session import interactive_accounting


def write(directory, name, data):
    (directory / name).write_bytes(data)
    return sha256(data).hexdigest()


class InteractiveTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ("target", "observer", "controls", "archive"):
            (self.root / name).mkdir()
        controls = self.root / "controls"
        archive = self.root / "archive"
        self.registry = {
            "version": 1,
            "limit": 8,
            "launch_sha256": write(self.root / "target", "launch.sh", b"test"),
            "profiles": {"archived": {
                "controls": str(controls), "archive": str(archive),
                "markers": {"packet-prepare": write(controls, "packet-prepare", b"")},
                "wires": {f"{wave}.json": write(archive, f"{wave}.json", b"{}")
                          for wave in session.WAVES},
            }},
        }
        self.sink = StringIO()

    def test_next_panel_arrives_after_previous_receipt(self):
        requested = '{"op":"panel","version":1,"profile":"archived"}\n'
        replies = iter([requested, requested, '{"op":"close","version":1}\n'])

        def read(_size):
            if runner.call_count == 1:
                self.assertIn('"status": "drained"', self.sink.getvalue())
                self.assertFalse((self.root / "observer/panel-2").exists())
            return next(replies)

        def fake_panel(root, number, *_):
            panel = root / f"panel-{number}"
            panel.mkdir()
            return panel

        with patch.object(session, "require_idle"), patch.object(
            session, "run_panel", side_effect=fake_panel
        ) as runner:
            source = StringIO()
            source.readline = read
            session.serve(self.root, self.registry, source, self.sink, StringIO())
        self.assertEqual(runner.call_count, 2)
        receipt = json.loads((self.root / "panel-2/interactive-receipt.json").read_text())
        self.assertEqual(receipt["profile"], "archived")
        self.assertEqual(receipt["wire_gate"], "exact")
        self.assertEqual([json.loads(line)["status"] for line in self.sink.getvalue().splitlines()],
                         ["ready", "drained", "drained", "closed"])

    def test_mutated_observer_controls_never_execute(self):
        (self.root / "controls/packet-prepare").write_text("changed")
        with patch.object(session, "require_idle"), patch.object(session, "run_panel") as runner:
            with self.assertRaisesRegex(ValueError, "sealed input changed"):
                session.serve(self.root, self.registry, StringIO(
                    '{"op":"panel","version":1,"profile":"archived"}\n'), self.sink, StringIO())
        runner.assert_not_called()
        self.assertFalse((self.root / "observer/panel-1").exists())

    def test_receipt_accounting_separates_idle_and_staging(self):
        second = 10**9
        receipt = dict(panel=1, wire_gate="exact", status="drained",
                       profile="archived", received_ns=3 * second, completed_ns=11 * second)
        records = [{"panel": 1, "start_ns": 4 * second}] + [{}] * 3 + [
            {"panel": 1, "end_ns": 10 * second}
        ]
        row, = interactive_accounting([receipt], records, second)["panels"]
        self.assertEqual(row["submission_idle_s"], 2)
        self.assertEqual(row["admission_and_staging_s"], 1)
        self.assertEqual(row["bracket_and_transition_s"], 6)
        self.assertEqual(row["post_drain_receipt_s"], 1)
        with self.assertRaisesRegex(ValueError, "does not match"):
            interactive_accounting([{**receipt, "completed_ns": 9 * second}], records, second)


if __name__ == "__main__":
    unittest.main()
