from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from assess_dense_qkvz_causal import receipt_inventory, rowsplit


class CausalReceipts(unittest.TestCase):
    def test_exact_inventory_both_hooks(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);obs=root/"observations";obs.mkdir()
            for kind in ("substitution","consumer"):
                for rank in range(2):
                    for wave in range(6):
                        (obs/f"dense-qkvz-{kind}-rank{rank}-wave{wave}.json").touch()
            receipt_inventory(root)
            (obs/"dense-qkvz-consumer-rank1-wave5.json").unlink()
            with self.assertRaises(ValueError):
                receipt_inventory(root)
            (obs/"dense-qkvz-consumer-rank1-wave8.json").touch()
            with self.assertRaises(ValueError):
                receipt_inventory(root)

    def test_peer_and_focal_are_independently_hashed(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"raw";p.write_bytes(b"peerfocal");a,b=rowsplit(p,4,9)
            p.write_bytes(b"PEERfocal");c,d=rowsplit(p,4,9)
            self.assertNotEqual(a,c);self.assertEqual(b,d)
            with self.assertRaises(ValueError):
                rowsplit(p,4,10)
