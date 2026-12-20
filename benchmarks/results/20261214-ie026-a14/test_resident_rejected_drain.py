"""The diagnostic drain preserves the original frozen wire rejection."""

from hashlib import sha256
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_resident_panels as runner


class RejectedDrainTest(unittest.TestCase):
    def run_case(self, expected_digest, retain, *, diagnostic=False, on=b"changed", off_after=b"frozen"):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            observer = root / "observer/panel-1"
            observer.mkdir(parents=True)
            (observer / "packet-prepare").touch()
            reference = root / "reference"
            reference.mkdir()
            for name in runner.WAVES:
                (reference / f"{name}.json").write_bytes(b"frozen")
            responses = iter((b"frozen", on, off_after))

            def wave(*_args, **_kwargs):
                (root / "panel-1/stock-peer-wire.json").write_bytes(next(responses))

            def tick():
                if (observer / "packet-drain").exists():
                    for rank in (0, 1):
                        (observer / f"packet-rank-{rank}-step-000.json").touch()
                return {"usage": {"completion_tokens": 1}}

            with (patch.object(runner, "require_idle"), patch.object(runner, "verify_ack"),
                  patch.object(runner, "tick", side_effect=tick),
                  patch.object(runner.subprocess, "run", side_effect=wave)):
                error = ("diagnostic-only" if diagnostic and retain else
                         "changed its frozen off-after wire" if off_after != b"frozen" else
                         "changed its frozen on wire")
                with self.assertRaisesRegex(ValueError, error):
                    runner.run_panel(root, 1, reference, StringIO(),
                                     retain_rejected_on_sha256=expected_digest, diagnostic_on=diagnostic)
            self.assertEqual((observer / "packet-drain").exists(), retain)
            self.assertEqual((root / "panel-1/rejected-on-retained.sha256").exists(),
                             retain and not diagnostic)
            receipt = root / "panel-1/diagnostic-on.sha256"
            self.assertEqual(receipt.exists(), retain and diagnostic)
            if receipt.exists():
                self.assertEqual(receipt.read_text().strip(), sha256(on).hexdigest())

    def test_diagnostic_on_drains_but_cannot_pass(self):
        for on in (b"changed", b"frozen"):
            with self.subTest(on=on):
                self.run_case(None, True, diagnostic=True, on=on)

    def test_diagnostic_on_does_not_waive_off_after(self):
        self.run_case(None, False, diagnostic=True, off_after=b"changed")

    def test_later_stale_panel_rejects_before_first_endpoint_request(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for number in (1, 2):
                observer = root / "observer" / f"panel-{number}"
                observer.mkdir(parents=True)
                (observer / "packet-prepare").touch()
            (observer / "packet-drain").touch()
            with patch.object(runner, "run_panel") as run_panel:
                with self.assertRaisesRegex(ValueError, "panel 2.*packet-drain"):
                    runner.run(root, (root, root), StringIO())
                run_panel.assert_not_called()
            self.assertFalse((root / "observer/resident-panel").exists())

    def test_preflight_rejects_prepared_json_before_endpoint_io(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for number in (1, 2):
                observer = root / "observer" / f"panel-{number}"
                observer.mkdir(parents=True)
                (observer / "packet-prepare").touch()
            fixture = observer / "oracle.json"
            fixture.write_text("{}")
            with patch.object(runner, "run_panel") as run_panel:
                with self.assertRaisesRegex(ValueError, "panel 2.*stale evidence oracle.json"):
                    runner.run(root, (root, root), StringIO())
                run_panel.assert_not_called()
            fixture.rename(fixture.with_suffix(".fixture"))
            runner.preflight(root, 2)

    def test_default_rejects_without_drain(self):
        self.run_case(None, False)

    def test_pinned_rejection_can_drain_but_still_fails(self):
        self.run_case(sha256(b"changed").hexdigest(), True)

    def test_unknown_rejection_never_drains(self):
        self.run_case(sha256(b"other").hexdigest(), False)


if __name__ == "__main__":
    unittest.main()
