import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from assess_dense_qkvz_input import assess, verify_wave


class DenseInputGate(unittest.TestCase):
    def test_raw_and_frozen_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            name = "layer2-gdn-rank0-case4-input.raw"
            path = directory / name
            with path.open("wb") as f:
                f.truncate(2292 * 4096)
            history = []
            focal = hashlib.sha256()
            for start in range(0, 2164, 64):
                stop = min(2164, start + 64)
                digest = hashlib.sha256(bytes((stop - start) * 4096))
                history.append(dict(start=start, stop=stop, sha256=digest.hexdigest()))
                focal.update(digest.digest())
            packed = hashlib.sha256(path.read_bytes()).hexdigest()
            record = dict(rank=0, rows=2292, dtype="torch.bfloat16", row_shape=[2048],
                          focal_start=128, history=history, operand=dict(
                              file=name, shape=[2292, 2048], sha256=packed))
            self.assertEqual(verify_wave(directory, record, 0, 4, focal.hexdigest()), packed)
            for candidate, rank, wave, expected in [
                (record, 0, 4, "0" * 64), (record, 1, 4, focal.hexdigest()),
                (record, 0, 5, focal.hexdigest()),
                (dict(record, history=history[:-1]), 0, 4, focal.hexdigest()),
                (dict(record, focal_start=0), 0, 4, focal.hexdigest()),
                (dict(record, history=[dict(history[0], start=1)] + history[1:]),
                 0, 4, focal.hexdigest()),
            ]:
                with self.assertRaises(ValueError):
                    verify_wave(directory, candidate, rank, wave, expected)
            with path.open("r+b") as raw:
                raw.write(b"X")  # Peer-only corruption leaves every focal block intact.
            with self.assertRaisesRegex(ValueError, "packed"):
                verify_wave(directory, record, 0, 4, focal.hexdigest())

            # A partial final BF16 word cannot authenticate as a completed capture.
            with path.open("r+b") as raw:
                raw.write(b"\x00")
                raw.truncate(2292 * 4096 - 1)
            with self.assertRaisesRegex(ValueError, "wrong raw input size"):
                verify_wave(directory, record, 0, 4, focal.hexdigest())

    def test_missing_wave(self):
        with patch("assess_dense_qkvz_input.read_lines", return_value=[{"stage": "input"}] * 5):
            with self.assertRaisesRegex(ValueError, "six"):
                assess(Path("."))


if __name__ == "__main__":
    unittest.main()
