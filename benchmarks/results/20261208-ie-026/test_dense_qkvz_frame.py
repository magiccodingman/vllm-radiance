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

    def test_rehashed_peer_corruption_survives_frame_hash_but_fails_frozen_proof(self):
        from unittest.mock import patch
        from replay_dense_qkvz_frames import verify_peer_prefix
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root/"frame"
            rows = 2168
            with path.open("wb") as out:
                out.truncate(rows*4096)
            path.chmod(0o600)
            prefix = hashlib.sha256(bytes(4*4096)).hexdigest()
            with patch.dict("replay_dense_qkvz_frames.PEER_PREFIX", {rows:prefix}):
                verify_peer_prefix(path,rows)
                with path.open("r+b") as out:
                    out.write(b"X")
                with path.open("rb") as raw:
                    receipt = dict(file=path.name,shape=[rows,2048],sha256=hashlib.file_digest(raw,"sha256").hexdigest())
                raw_frame(root,receipt,path.name,rows,2048)
                with self.assertRaisesRegex(ValueError, "peer prefix"):
                    verify_peer_prefix(path,rows)

    def test_swapped_native_weight_descriptor(self):
        import json
        from replay_dense_qkvz_frames import WEIGHTS, verify_weight_descriptor
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            path=root/"layer2-gdn-weight-qkvz-rank-0.json"
            receipt=dict(rank=0,layer=2,stage="qkvz",shape=[6144,2048],stride=[2048,1],
                         dtype="torch.bfloat16",sha256=WEIGHTS[0])
            path.write_text(json.dumps(receipt))
            verify_weight_descriptor(root,0)
            for change in [dict(rank=1),dict(sha256=WEIGHTS[1]),dict(stride=[1,6144])]:
                path.write_text(json.dumps(receipt | change))
                with self.assertRaises(ValueError):
                    verify_weight_descriptor(root,0)
