import json
from pathlib import Path
import tempfile
import unittest

from assess_peer_head import assess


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

    def test_probe_drift_rejected(self):
        (self.root / "parameter/on/second.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "wire drift"):
            self.run_check()


if __name__ == "__main__":
    unittest.main()
