import copy
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from qwen_r9700_lab.qsa_reference_bundle import (
    admit_cell, build_bundle, encode, load_bundle, resolve_owned_prefill, validate,
)


class ReferenceBundleTests(unittest.TestCase):
    def setUp(self):
        self.rows = {"input": "a"*64, "raw-q": "b"*64, "raw-k": "c"*64}
        self.site = {
            "weight": "d"*64, "pieces": ["k"],
            "ranks": {rank: {packed: {"first_row": first, "rows": self.rows, "reference": {"k": "e"*64}}
                             for packed, first in (("2846", 1422), ("2853", 0))}
                      for rank in ("0", "1")},
        }
        self.bundle = validate({"version": 1, "descriptor": "qwen4-replicated-bf16-index-qk",
                                "image": "sha256:"+"f"*64, "sites": {"7": self.site}})

    def test_rejects_different_owner_weight_and_stock_input(self):
        valid = 7, 1, 2853, 0, 1424, "d"*64, self.rows
        self.assertEqual(admit_cell(self.bundle, *valid), {"k": "e"*64})
        for index, replacement in ((0, 11), (1, 2), (2, 2846), (3, 1), (4, 1423),
                                   (5, "9"*64), (6, dict(self.rows, input="9"*64))):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "do not match"):
                fields = list(valid)
                fields[index] = replacement
                admit_cell(self.bundle, *fields)

    def test_peer_geometry_bundle_cannot_cross_original_geometry(self):
        peer = copy.deepcopy(self.bundle)
        peer["version"] = 2
        with self.assertRaisesRegex(ValueError, "both authenticated"):
            validate(peer)
        for cells in peer["sites"]["7"]["ranks"].values():
            cells["2718"] = dict(cells.pop("2846"), first_row=1294)
            cells["2725"] = dict(cells.pop("2853"), first_row=1301)
        validate(peer)
        self.assertEqual(admit_cell(peer, 7, 0, 2725, 1301, 1424, "d"*64, self.rows), {"k": "e"*64})
        for bundle, packed, first in ((peer, 2853, 0), (self.bundle, 2725, 1301), (peer, 2725, 0)):
            with self.assertRaisesRegex(ValueError, "do not match"):
                admit_cell(bundle, 7, 0, packed, first, 1424, "d"*64, self.rows)

    def test_live_owner_requires_complete_unpadded_piecewise_geometry(self):
        request = "ie023-fixture-01234567"
        requests = ["unrelated", request]
        positions = list(range(1422)) + list(range(10880, 12304))
        starts = [0, 1422, 2846]

        def resolve(rows=positions, splits=starts, mode="PIECEWISE", padded=2846):
            return resolve_owned_prefill(self.bundle, "ie023-fixture", requests, rows, splits,
                                         graph_mode=mode, padded_rows=padded)

        self.assertEqual(resolve(), slice(1422, 2846))
        with self.assertRaisesRegex(ValueError, "graph mode or geometry"):
            resolve(mode="FULL")
        with self.assertRaisesRegex(ValueError, "graph mode or geometry"):
            resolve(padded=2850)
        stale = positions[:-1] + [12304]
        with self.assertRaisesRegex(ValueError, "complete sealed owner span"):
            resolve(rows=stale)
        self.assertIsNone(resolve_owned_prefill(
            self.bundle, "ie023-fixture", [request], [12304], [0, 1],
            graph_mode="FULL", padded_rows=1,
        ))
        wrong_owner = requests.copy()
        wrong_owner[1] = "ie023-fixture-other-01234567"
        self.assertIsNone(resolve_owned_prefill(
            self.bundle, "ie023-fixture", wrong_owner, positions, starts,
            graph_mode="FULL", padded_rows=2846,
        ))

    def test_fresh_prefill_ownership_survives_grouped_relocation(self):
        from qwen_r9700_lab.projection_ownership import DISABLED, sealed_prefill_bounds

        focal = "cmpl-scope-a-001122aa"
        peer = "cmpl-scope-b-8800eeff"
        prompt = list(range(2164))
        peer_rows = list(range(128))
        plan = {"scope-a": (0, 2163)}
        kwargs = dict(first=0, span=2164, packed_sizes=(2164, 2292))

        self.assertEqual(sealed_prefill_bounds([focal], prompt, [0, 2164], plan, **kwargs),
                         (((0, 2163),), 0))
        for requests, positions, starts, bounds, offset in (
            ([peer, focal], peer_rows + prompt, [0, 128, 2292], (DISABLED, (0, 2163)), 128),
            ([focal, peer], prompt + peer_rows, [0, 2164, 2292], ((0, 2163), DISABLED), 0),
        ):
            self.assertEqual(sealed_prefill_bounds(requests, positions, starts, plan, **kwargs),
                             (bounds, offset))
        self.assertIsNone(sealed_prefill_bounds([peer], prompt, [0, 2164], plan, **kwargs))
        with self.assertRaisesRegex(ValueError, "complete sealed owner span"):
            sealed_prefill_bounds([peer, focal], peer_rows + list(range(1, 2165)),
                                  [0, 128, 2292], plan, **kwargs)
        with self.assertRaisesRegex(ValueError, "padding cannot own"):
            sealed_prefill_bounds([focal], prompt + peer_rows, [0, 2164, 2292], plan, **kwargs)

    def test_tampered_bundle_and_inconsistent_reference_fail(self):
        raw = encode(self.bundle)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bundle.json"
            path.write_bytes(raw)
            self.assertEqual(load_bundle(path, sha256(raw).hexdigest()), self.bundle)
            path.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "authentication"):
                load_bundle(path, sha256(raw).hexdigest())
        divergent = copy.deepcopy(self.bundle)
        divergent["sites"]["7"]["ranks"]["0"]["2853"]["reference"]["k"] = "0"*64
        with self.assertRaisesRegex(ValueError, "independent reference differs"):
            validate(divergent)

    def test_build_rejects_query_seal_for_different_operands(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            k_ranks = {rank: {packed: {"rows": cell["rows"], "first_row": cell["first_row"],
                                      "focal_k_reference": cell["reference"]["k"]}
                              for packed, cell in geo.items()}
                       for rank, geo in self.site["ranks"].items()}
            for layer in (7, 11):
                (root / f"qsa-layer{layer}-owned-seal.json").write_text(json.dumps(
                    dict(layer=layer, span=1424, weight=self.site["weight"], ranks=k_ranks)))
            q_ranks = {rank: {packed: {"rows": cell["rows"], "first_row": cell["first_row"],
                                      "focal_q_reference": "9"*64}
                              for packed, cell in geo.items()} for rank, geo in k_ranks.items()}
            q_ranks["1"]["2853"]["rows"] = dict(self.rows, input="9"*64)
            (root / "qsa-layer11-query-seal.json").write_text(json.dumps(
                dict(layer=11, span=1424, weight=self.site["weight"], ranks=q_ranks)))
            with self.assertRaisesRegex(ValueError, "different stock operands"):
                build_bundle(root, self.bundle["image"], (7, 11))
