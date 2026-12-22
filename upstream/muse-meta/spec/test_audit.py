"""Small fixture for the trusted RAD2 payload comparison."""

import io
import struct
import unittest

from audit import scan_file


def fixture(head=b"h", draft=b"d", target=b"t"):
    names = [b"output.weight", b"dflash.draft_head.weight", b"dflash.fc.weight"]
    strings = b"\0".join(names) + b"\0"
    header = [0] * 16
    header[7:9] = (128, len(strings))
    header[11:13] = (128 + len(strings), len(names))
    buf = bytearray(struct.pack("<16Q", *header) + strings)
    offset = len(buf) + 136 * len(names)
    for i, name in enumerate(names):
        entry = [0] * 20
        entry[0] = strings.index(name)
        entry[-4:-2] = offset + i, 1
        buf.extend(struct.pack("<3QII6q4i5Q", *entry))
    return io.BytesIO(buf + target + head + draft)


class Retention(unittest.TestCase):
    def test_scope(self):
        base = scan_file("base", fixture())
        self.assertEqual(base, scan_file("replacement", fixture(draft=b"x")))
        self.assertNotEqual(base, scan_file("head", fixture(head=b"x")))
        self.assertNotEqual(base, scan_file("target", fixture(target=b"x")))

    def test_short_head(self):
        src = fixture()
        src.truncate(len(src.getvalue()) - 2)
        with self.assertRaises(EOFError):
            scan_file("short", src)


if __name__ == "__main__":
    unittest.main()
