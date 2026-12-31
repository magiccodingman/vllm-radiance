"""Synthetic log rejection checks. None of these are hardware receipts."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import prepare_concurrency as prep
from g32.fleet_gate import devices, events


class FleetHost(unittest.TestCase):
    base = (
        "kv_full full 13 layers page 32.50 KiB\nkv_sliding page 158.44 KiB\n" * 2
        + "Muse fleet KV: 192 MiB host ceiling\n" * 4
    )
    demote = "".join(
        f"Muse fleet KV: rank {r} demoted 2097152 bytes, host now 2097152\n"
        for r in range(2)
    )
    promote = "".join(
        f"Muse fleet KV: rank {r} promoted 2097152 bytes, host now 0\n"
        for r in range(2)
    )

    def test_modes(self):
        events(self.base, 192, "resident")
        events(self.base + "Muse fleet KV: host growth, 2097152 bytes", 192, "growth")
        self.assertEqual(
            events(self.base + self.demote + self.promote, 192, "cycle")["promoted"],
            4194304,
        )
        for log in [
            self.base,
            self.base + self.promote + self.demote,
            self.base + self.demote + self.promote.splitlines()[0],
            self.base + self.demote + self.promote + "GPU reset",
            self.base + self.demote.replace("2097152", "999999999") + self.promote,
        ]:
            with self.assertRaises(ValueError):
                events(log, 192, "cycle")
        with self.assertRaises(ValueError):
            events(self.base + self.demote, 192, "resident")

    def test_two_cards(self):
        sample = "".join(
            f"Muse fleet roundtrip: aql card {i}, 4 cycles passed\n" for i in range(2)
        )
        self.assertEqual(devices(sample), "aql")
        for s in [
            sample.splitlines()[0],
            sample.replace("aql", "host"),
            sample + "FAIL",
        ]:
            with self.assertRaises(ValueError):
                devices(s)

    def test_build_guards(self):
        with TemporaryDirectory() as d:
            for args in (
                {"tp": 1, "returning": True},
                {"tp": 2},
                {"tp": 2, "returning": True, "muse_g32": False},
                {"tp": 2, "returning": True, "active_host": True},
            ):
                with self.assertRaises(ValueError):
                    prep.stage(Path(d), Path(d) / "out", fleet_host=True, **args)
