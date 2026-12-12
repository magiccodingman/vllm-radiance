import hashlib
from pathlib import Path
import tempfile
import unittest

from replay_dense_qkvz_frames import raw_frame


class Frame(unittest.TestCase):
    def test_bytes_layout_and_custody(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p = root / "a.raw"
            data = bytes(range(8))
            p.write_bytes(data)
            p.chmod(0o600)
            receipt = dict(file=p.name, shape=[2, 2], sha256=hashlib.sha256(data).hexdigest())
            self.assertEqual(raw_frame(root, receipt, p.name, 2, 2), p)
            for change in [dict(shape=[1, 4]), dict(sha256="0"*64), dict(file="../a.raw")]:
                with self.assertRaises(ValueError):
                    raw_frame(root, receipt | change, p.name, 2, 2)
            p.chmod(0o644)
            with self.assertRaises(ValueError):
                raw_frame(root, receipt, p.name, 2, 2)
