import json
from pathlib import Path
import tempfile
import unittest

from assess_discard import validate_exchange
from assess_flip import select
from peer_head import trailing_solo
from assess_peer_head import assess, check_owner


class PeerHistory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "trace").mkdir()
        for mode in ("peeronly", "second"):
            peer = dict(prompt_token_ids=[13]*11, token_ids=[198, 760, 27867],
                        text="fixture", finish_reason="length",
                        logprobs={"top_logprobs": [1, 2, 3 if mode == "peeronly" else 4]})
            for name in [mode + "/0", "before/" + mode, "on/" + mode, "after/" + mode]:
                path = self.root / "parameter" / (name + ".json")
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_text(json.dumps({"peer": peer}))
        self.rows = [dict(position=p, consumed=t, mode=m, head=1, logits=1)
                     for m in ("peeronly", "second")
                     for p, t in [(10, 13), (11, 198), (12, 4699), (12, 760)]]

        for row in self.rows:
            paired = row["mode"] == "second"
            width = 1 if row["position"] == 10 else 4
            offsets = [0, 4, 4 + width] if paired else [0, width]
            row.update(owners=["ordered-0", "ordered-1"] if paired else ["peer-0"],
                       offsets=offsets, rows=offsets[-1], row=offsets[-2],
                       call=row["position"] - 10)

    def test_recorded_ownership(self):
        data = json.loads(Path(__file__).with_name("a02-head.json").read_text())
        for rank, rows in enumerate(data["ranks"]):
            for pair in rows:
                check_owner(pair["solo"], rank)
                check_owner(pair["paired"], rank)

    def test_matching_id_wrong_origin(self):
        for key, value in (("owners", ["ordered-1"]), ("row", 0), ("row", 5),
                           ("offsets", [0, 3, 8]), ("rows", 4), ("call", 1)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "owner"):
                check_owner(dict(self.rows[-1], rank=0, **{key: value}), 0)

    def run_check(self):
        for rank in (0, 1):
            (self.root / "trace" / f"rank{rank}.jsonl").write_text(
                "".join(json.dumps(dict(row, rank=rank)) + "\n" for row in self.rows))
        return assess(self.root, self.root)

    def test_rejected_position_retained_separately(self):
        result = self.run_check()
        self.assertEqual([r["consumed"] for r in result["rejected"]], [4699]*4)
        self.assertEqual(result["ranks"][1][2]["paired"]["consumed"], 760)

    def test_duplicate_matching_row_rejected(self):
        self.rows.append(self.rows[-1])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.run_check()

    def test_wrong_history_rejected(self):
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.run_check()

    def test_rejected_draft_cannot_rejoin_history(self):
        rows = [dict(call=c, rank=0, mode="peeronly", owners=["peer-0"],
                     offsets=[0, n], rows=n, row=i, position=p, consumed=t)
                for c, n, i, p, t in [(0, 3, 0, 10, 13), (0, 3, 1, 11, 999),
                                     (0, 3, 2, 12, 760), (1, 2, 0, 11, 198),
                                     (1, 2, 1, 12, 760)]]
        history = [13, 198, 760]
        self.assertIs(select(rows, "peeronly", 0, history), rows[-1])
        rows[3]["consumed"] = 999
        with self.assertRaisesRegex(ValueError, "unmatched"):
            select(rows, "peeronly", 0, history)

    def test_exchange_must_preserve_first_rejected_and_other_owner(self):
        trial = [760, 3274, 1220, 460]
        capture = dict(mode="second", rank=0,
                       before=[[1, 2, 3], [3274, 1902, 460]],
                       after=[[1, 2, 3], trial[1:]])
        validate_exchange(capture, 0, "second", trial)
        for i, j in [(0, 1), (1, 0), (1, 1), (1, 2)]:
            capture["after"][i][j] += 1
            with self.assertRaises(ValueError):
                validate_exchange(capture, 0, "second", trial)
            capture["after"][i][j] -= 1

    def test_drain_boundary(self):
        calls = {"peeronly": 8}
        self.assertTrue(trailing_solo("second", ["peer-0"], calls))
        for owners in (["ordered-1"], ["peer-0", "ordered-1"], ["peer-0", "peer-0"]):
            self.assertFalse(trailing_solo("second", owners, calls))
        for count in ({"peeronly": 7}, {"peeronly": 8, "second": 1}):
            self.assertFalse(trailing_solo("second", ["peer-0"], count))

    def test_probe_drift_rejected(self):
        (self.root / "parameter/on/second.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "wire drift"):
            self.run_check()


if __name__ == "__main__":
    unittest.main()
