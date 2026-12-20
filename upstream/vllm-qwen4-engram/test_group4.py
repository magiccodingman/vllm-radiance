"""Exercise the exact installed branch body with a CPU dispatch spy."""
import unittest

import torch

from install_group4 import HOOK, patch


class Group4(unittest.TestCase):
    def test_drift(self):
        with self.assertRaises(ValueError):
            patch(b"unexpected upstream")

    def test_dispatch(self):
        calls = []

        def stock(x, w):
            calls.append(x.shape[0])
            return x @ w.T

        scope = dict(torch=torch, rocm_unquantized_gemm_impl=stock)
        exec("def route(x, weight, bias=None, use_skinny_n5to8=True):\n"
             "    n, m = len(x), len(weight)\n" + HOOK + "    return None\n", scope)
        scope.update(_RADIANCE_GROUP4=True, lmhead_skinny_guard_permits=lambda w, n: n == 4)
        x = torch.arange(256, dtype=torch.bfloat16).view(8, 32)
        w = torch.eye(32, dtype=x.dtype)
        route = scope["route"]
        self.assertTrue(torch.equal(route(x, w), x))
        self.assertEqual(calls, [4, 4])
        for n in (1, 4, 5, 6, 7):
            self.assertIsNone(route(x[:n], w))
        self.assertIsNone(route(x.float(), w.float()))
        self.assertIsNone(route(x, w, bias=x))
        self.assertIsNone(route(x, w, use_skinny_n5to8=False))
        self.assertIsNone(route(x, w[:8]))
        self.assertIsNone(route(x[:, ::2], w))
        scope["_RADIANCE_GROUP4"] = False
        self.assertIsNone(route(x, w))
        scope.update(_RADIANCE_GROUP4=True, lmhead_skinny_guard_permits=lambda w, n: False)
        self.assertIsNone(route(x, w))
        self.assertEqual(calls, [4, 4])


if __name__ == "__main__":
    unittest.main()
