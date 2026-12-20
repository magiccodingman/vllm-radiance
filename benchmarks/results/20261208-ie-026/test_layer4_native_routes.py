"""Check AITER routing order, BF16 weight custody and repeated TP2 observations on CPU."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from assess_layer4_native_routes import assess
from native_layer4_routes import COORDS, STOCK, token_slot_weights
from replay_layer4_native_routes import canonical_ranks, route_difference, compare_rows


def arrays():
    ids = np.array([[7, 1, 33, 2, 5, 0, 4, 3], [2, 19, 4, 1, 37, 9, 0, 3]], dtype=np.int16)
    weights = np.arange(16, dtype=np.uint16).reshape(2, 8) + 0x3c00
    gather = np.argsort(ids.ravel(), kind="stable").astype(np.uint16)
    scatter = np.argsort(gather).astype(np.uint16)
    hist = np.bincount(ids.ravel(), minlength=256).astype(np.int32)
    return ids, weights, gather, scatter, hist


def witness(row, col):
    return dict(row=row, column=col, native_ids=list(range(8)), native_weight_words=list(range(8)), logit_word=1)


class NativeRouteTests(unittest.TestCase):
    def test_recovers_exact_token_slots(self):
        ids, weights, gather, scatter, hist = arrays()
        actual = token_slot_weights(ids, weights.ravel()[gather], gather, scatter, hist)
        np.testing.assert_array_equal(actual, weights)

    def test_bad_receipts_fail(self):
        for fault in ("inverted", "duplicate", "wrong-expert", "weight-dtype", "hist", "width", "bad-weight"):
            with self.subTest(fault=fault):
                ids, w, g, s, h = arrays()
                w = w.ravel()[g]
                if fault == "inverted":
                    g, s = s, g
                elif fault == "duplicate":
                    ids[0, 0] = ids[0, 1]
                elif fault == "wrong-expert":
                    ids.flat[0] = 255
                elif fault == "weight-dtype":
                    w = w.astype(np.float32)
                elif fault == "hist":
                    h[0] += 1
                elif fault == "width":
                    g = g.astype(np.int32)
                else:
                    w[0] = 0xffaa
                with self.assertRaises(ValueError):
                    token_slot_weights(ids, w, g, s, h)

    def test_differentiates_slot_permutation_from_changed_expert_weight(self):
        left = dict(witnesses=[witness(r, c) for r, c in COORDS], focal_ids_sha256="a", focal_weights_sha256="b")
        right = deepcopy(left)
        right["witnesses"][0]["native_ids"].reverse()
        right["witnesses"][0]["native_weight_words"].reverse()
        right["witnesses"][1]["native_weight_words"][2] += 1
        changed = route_difference(left, right)["witnesses"]
        self.assertTrue(changed[0]["ordered_ids_changed"])
        self.assertFalse(changed[0]["expert_set_changed"] or changed[0]["by_expert_weights_changed"])
        self.assertTrue(changed[1]["by_expert_weights_changed"])
        self.assertFalse(changed[1]["expert_set_changed"])

    def test_full_focal_reorder_ties_membership_and_weights(self):
        ids = np.tile(np.arange(8, dtype=np.int16), (4, 1))
        weights = np.tile(np.array([4, 4, 3, 3, 2, 2, 1, 1], dtype=np.uint16), (4, 1))
        other, vals = ids.copy(), weights.copy()
        other[0, :2] = [1, 0]  # Reorder equally weighted experts.
        other[1, -1] = 99
        other[2, -1] = 98
        vals[2, 0] = 6  # Membership and a shared expert weight both change.
        vals[3, 2] = 5
        result = compare_rows((ids, weights), (other, vals))
        self.assertEqual(result["changed_focal_rows"], {"ordered_ids":[0,1,2], "membership":[1,2],
                         "order_only_ids":[0], "slot_weights":[2,3],
                         "shared_expert_weights":[2,3], "expert_weight_map":[1,2,3]})
        other[1, 3] = other[1, 4]
        with self.assertRaisesRegex(ValueError, "membership"):
            compare_rows((ids, weights), (other, vals))

    def test_assessor_requires_both_ranks_and_repeatable_native_words(self):
        with TemporaryDirectory() as directory:
            run = Path(directory)
            obs = run / "observations"
            obs.mkdir()
            base = [witness(r, c) for r, c in COORDS]
            for rank in (0, 1):
                rows = [dict(rank=rank, rows=m, focal_start=m-2164, logits_sha256=STOCK[m], id_dtype="int16",
                             weight_dtype="bfloat16", apply_router_weight_on_input=False, focal_ids_sha256="a",
                             focal_weights_sha256="b", witnesses=base) for m in (2164, 2164, 2164, 2292, 2292)]
                leaf = obs / f"layer4-native-routes-rank-{rank}.jsonl"
                leaf.write_text("\n".join(map(json.dumps, rows)))
            self.assertTrue(assess(run)["rank_payloads_equal"])
            rows[-1]["focal_weights_sha256"] = "wrong"
            leaf.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaisesRegex(ValueError, "within a matched geometry"):
                assess(run)

    def test_reference_rank_preserves_ties_at_top_eight(self):
        words = np.zeros((2164, 256), dtype=np.uint16)
        words[842, :4] = 0x4000
        words[842, [164, 165]] = 0x3f80
        words[1594, :2] = 0x4000
        words[1594, [227, 228]] = 0x3f80
        result = {r["row"]: r for r in canonical_ranks(words)}
        self.assertEqual((result[842]["strictly_higher"], result[842]["ties_including_self"]), (4, 2))
        self.assertEqual((result[1594]["strictly_higher"], result[1594]["ties_including_self"]), (2, 2))


class LayerTwoRoutes(unittest.TestCase):
    def test_certificate_and_frame_identity_before_raw_write(self):
        from unittest.mock import patch
        from hashlib import sha256
        from native_layer2_routes import observed
        rows = 2164
        ids = np.tile(np.arange(8, dtype=np.int16), (rows,1))
        weights = np.ones((rows,8), dtype=np.uint16)
        logit = "f" * 64
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/"layer2-route-projection-certificate.json"
            source.write_text(json.dumps({"sites":{"router":{"0":{"site":"router",
                "rank":0,"packed":[["operand",logit]]*6}}}}))
            seal = sha256(source.read_bytes()).hexdigest()
            with patch.dict("os.environ",RADIANCE_LAYER2_ROUTE_CERT_SHA256=seal):
                for fault in ("0"*64, None):
                    with self.assertRaises(ValueError):
                        observed(root,rows,0,0,fault,ids,weights,False)
                with self.assertRaises(ValueError):
                    observed(root,rows,0,0,logit,ids,weights,True)
                observed(root,rows,0,0,logit,ids,weights,False)
                rec=json.loads((root/"native-layer2-route-rank0-wave0.json").read_bytes())
                self.assertEqual(rec["ids"]["focal"],sha256(ids.tobytes()).hexdigest())
                self.assertEqual(rec["weights"]["peer"],sha256(b"").hexdigest())
                self.assertEqual((root/rec["weights"]["file"]).stat().st_mode & 0o777,0o600)
                with self.assertRaises(FileExistsError):
                    observed(root,rows,0,0,logit,ids,weights,False)

    def test_six_wave_native_evidence_and_raw_corruption(self):
        from hashlib import sha256
        from unittest.mock import patch
        from native_layer2_routes import observed, ROWS
        from assess_native_layer2_routes import assess
        with TemporaryDirectory() as directory:
            root=Path(directory)
            obs=root/"observations"
            obs.mkdir()
            cert=obs/"layer2-route-projection-certificate.json"
            cert.write_text(json.dumps({"sites":{"router":{str(r):dict(
                site="router",rank=r,packed=[["operand",str(w)] for w in range(6)])
                for r in (0,1)}}}))
            checksum=sha256(cert.read_bytes()).hexdigest()
            with patch.dict("os.environ",RADIANCE_LAYER2_ROUTE_CERT_SHA256=checksum):
                for r in (0,1):
                    for w,n in enumerate(ROWS):
                        ids=np.tile(np.arange(8,dtype=np.int16),(n,1))
                        weights=np.full((n,8),0x3e00,dtype=np.uint16)
                        if w>=4:
                            ids[-2164:][0,0]=99
                            weights[-2164:][1,1]+=1
                        observed(obs,n,r,w,str(w),ids,weights,False)
            result=assess(root,cert,checksum)["stock_solo_vs_mixed"]["changed_focal_rows"]
            self.assertEqual(result["membership"],[0])
            self.assertEqual(result["shared_expert_weights"],[1])
            data=obs/"native-layer2-route-rank1-wave5-ids.raw"
            with data.open("r+b") as handle:
                handle.write(b"\xff\xff")
            with self.assertRaisesRegex(ValueError,"differs from receipt"):
                assess(root,cert,checksum)

class LateLayerRoutes(unittest.TestCase):
    def test_frozen_router_blocks_required_before_private_route_write(self):
        from hashlib import sha256
        from unittest.mock import patch
        from native_layer2_routes import digest, observe_late_layer

        rows = 2164
        words = np.zeros((rows, 256), dtype=np.uint16)
        ids = np.tile(np.arange(8, dtype=np.int16), (rows, 1))
        weights = np.full((rows, 8), 0x3e00, dtype=np.uint16)
        history = [{"start": start, "stop": min(start + 64, rows),
                    "sha256": digest(words[start:start + 64])} for start in range(0, rows, 64)]
        for layer in (5, 6):
            with self.subTest(layer=layer), TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / f"layer{layer}-native-router-history.json"
                path.write_text(json.dumps({"ranks": [[{
                    "rank": 0, "wave": 0, "rows": rows, "history": history,
                }]]}))
                seal = sha256(path.read_bytes()).hexdigest()
                modified = words.copy()
                modified[2163, 81] = 1
                with patch.dict("os.environ", {f"RADIANCE_LAYER{layer}_ROUTE_SHA256": seal}):
                    with self.assertRaisesRegex(ValueError, "differ from frozen"):
                        observe_late_layer(root, rows, 0, 0, modified, ids, weights, False, layer=layer)
                    self.assertEqual(list(root.glob("*.raw")), [])
                    observe_late_layer(root, rows, 0, 0, words, ids, weights, False, layer=layer)
                receipt = json.loads((root / f"native-layer{layer}-route-rank0-wave0.json").read_bytes())
                self.assertEqual(receipt["focal_logits_sha256"], digest(words))
                self.assertEqual((root / receipt["weights"]["file"]).stat().st_mode & 0o777, 0o600)

    def test_layer_six_weight_replay_preserves_peers_and_rejects_stale_words(self):
        from native_layer2_routes import digest, weight_substitution

        ids = np.tile(np.arange(8, dtype=np.int16), (2292, 1))
        weights = np.full((2292, 8), 0x3e00, dtype=np.uint16)
        gather = np.argsort(ids.ravel(), kind="stable")
        scatter = np.argsort(gather).astype(np.uint16)
        expected = weights.copy()
        expected[2174, :2] = [0x3dff, 0x3e01]
        plan = {"rows": 2292, "start": 128, "ids_sha256": digest(ids),
                "stock_weights_sha256": digest(weights),
                "solo_focal_weights_sha256": digest(expected[128:]),
                "updates": [[2046, 0, 0, 0x3e00, 0x3dff],
                            [2046, 1, 1, 0x3e00, 0x3e01]]}
        indices, words, target = weight_substitution(plan, ids, weights, scatter, layer=6)
        packed = weights.ravel()[gather].copy()
        packed[indices] = words
        np.testing.assert_array_equal(packed[scatter].reshape(2292, 8), target)
        np.testing.assert_array_equal(target[:128], weights[:128])
        self.assertEqual(np.count_nonzero(target != weights), 2)
        plan["updates"][0][3] = 0x3e02
        with self.assertRaisesRegex(ValueError, "differs from the frozen route"):
            weight_substitution(plan, ids, weights, scatter, layer=6)
