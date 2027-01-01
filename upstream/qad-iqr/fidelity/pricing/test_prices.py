"""Read-only regression checks on the original Muse research workspace."""

import unittest
from types import SimpleNamespace

from prices import (
    BASE,
    BASE_BYTES,
    BASE_SHA,
    HIGH,
    KV,
    LOW,
    align,
    donor,
    overlay,
    proposals,
    selection,
    validate,
)


class RoutingStub:
    kind = "INT4"
    sha = BASE_SHA
    obj = donor(BASE)

    def read(self, key):
        return self.obj.path.name


class PriceTests(unittest.TestCase):
    def test_sizes_and_layout(self):
        b = donor(BASE)
        self.assertEqual(len(b.items), 575)
        for name, patch in proposals().items():
            with self.subTest(name=name):
                total = b.h[21]
                for key, original in b.items.items():
                    d = donor(patch.get(key, BASE))
                    item = d.items[key]
                    self.assertEqual(item[4:15], original[4:15])
                    total += align(item[17])
                    for i in range(item[15], item[15] + item[14]):
                        off, n = d.plane(i)
                        self.assertTrue(item[16] <= off <= item[16] + item[17] - n)
                self.assertEqual(total, BASE_BYTES)

    def test_invalid_swaps(self):
        with self.assertRaises(ValueError):
            validate({"output.weight": HIGH})
        with self.assertRaises(ValueError):
            selection("gate1+gate4")
        with self.assertRaises(ValueError):
            validate(dict([next(iter(selection("v48").items()))]))
        with self.assertRaises(ValueError):
            overlay(SimpleNamespace(kind="INT4", sha="wrong"), "v48")

    def test_virtual_read(self):
        b = RoutingStub()
        name = "v48+gate4"
        patch = selection(name)
        self.assertEqual(set(patch.values()), {KV, LOW, HIGH})
        v = overlay(b, name)
        self.assertNotEqual(v.sha, BASE_SHA)
        for key in b.obj.items:
            self.assertEqual(v.read(key), patch.get(key, BASE))
            self.assertEqual(b.read(key), BASE)


if __name__ == "__main__":
    unittest.main()
