import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from check_order import compare


class OrderTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.roots = [Path(tmp.name) / arm for arm in ("target", "candidate")]
        for root in self.roots:
            for mode in ("solo", "peeronly", "grouped", "first", "second"):
                folder = root / "parameter" / mode
                folder.mkdir(parents=True)
                for i in range(3):
                    data = {role: {"prompt_token_ids": [token], "token_ids": [3],
                                   "text": "x", "finish_reason": "stop",
                                   "logprobs": {"top_logprobs": [{"x": -0.1, "y": -3}]}}
                            for role, token in (("peer", 1), ("focal", 2))}
                    (folder / f"{i}.json").write_text(json.dumps(data))

    def test_repeated_but_wrong_peer(self):
        self.assertTrue(compare(*self.roots)["passed"])
        for path in (self.roots[1] / "parameter/second").glob("*.json"):
            data = json.loads(path.read_text())
            data["peer"].update(token_ids=[4], text="y")
            path.write_text(json.dumps(data))
        report = compare(*self.roots)
        self.assertFalse(report["passed"])
        self.assertEqual(report["candidate"]["peer"]["second"]["exact"], 3)
        self.assertEqual(report["peer_cross"]["second"]["exact"], 0)

    def test_prompt_swap(self):
        path = self.roots[1] / "parameter/first/1.json"
        data = json.loads(path.read_text())
        data["peer"], data["focal"] = data["focal"], data["peer"]
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "different input"):
            compare(*self.roots)


if __name__ == "__main__":
    unittest.main()
