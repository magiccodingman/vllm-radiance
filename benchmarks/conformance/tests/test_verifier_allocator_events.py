import unittest

from qwen_r9700_lab.verifier_allocator_events import latest_allocations


class AllocatorEventTest(unittest.TestCase):
    def test_reuse_advances_lifetime_and_separates_pools(self):
        events = [
            dict(seq=0, clock_ns=1, event="allocated", pool=10, blocks=[5]),
            dict(seq=1, clock_ns=2, event="prefix_lookup_hit", pool=10),
            dict(seq=2, clock_ns=3, event="allocated", pool=20, blocks=[5]),
            dict(seq=3, clock_ns=4, event="allocated", pool=10, blocks=[5]),
        ]
        self.assertEqual(latest_allocations(events, 2), {10: {5: 1}})
        self.assertEqual(latest_allocations(events, 3), {10: {5: 1}, 20: {5: 3}})
        self.assertEqual(latest_allocations(events, 4), {10: {5: 4}, 20: {5: 3}})

    def test_rejects_incomplete_or_reordered_lifetime_evidence(self):
        a = dict(seq=0, clock_ns=2, event="allocated", pool=10, blocks=[5])
        for b in (
            dict(a, seq=2),
            dict(a, seq=1, event="truncated"),
            dict(a, seq=1, clock_ns=1),
        ):
            with self.subTest(event=b), self.assertRaises(ValueError):
                latest_allocations([a, b], 99)
