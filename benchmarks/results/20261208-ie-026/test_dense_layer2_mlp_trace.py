import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256

from assess_dense_layer2_mlp_trace import ROWS, summarize, authenticated_streams


class FullHistory(unittest.TestCase):
    @staticmethod
    def events():
        return [dict(rows=rows,rank=0,stage="input",history=[
            dict(start=i,stop=min(i+64,2164),sha256="1"*64 if w>=4 and i==128 else "0"*64)
            for i in range(0,2164,64)]) for w,rows in enumerate(ROWS)]

    def test_disjoint_row_change_and_repeat(self):
        records=self.events()
        self.assertEqual(summarize(records,("input",),0)["4"]["input"],[2])
        records[-1]["history"][0]["sha256"]="2"*64
        with self.assertRaisesRegex(ValueError,"mixed repeat"):
            summarize(records,("input",),0)

    def test_missing_tail(self):
        records=self.events()
        records[2]["history"].pop()
        with self.assertRaisesRegex(ValueError,"full focal"):
            summarize(records,("input",),0)


    def test_missing_digest(self):
        records=self.events();records[4]["history"][0].pop("sha256")
        with self.assertRaisesRegex(ValueError,"block digest"):
            summarize(records,("input",),0)

    def test_missing_archived_stream(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);obs=root/"observations";obs.mkdir()
            p=obs/"state.jsonl";p.write_bytes(b"{}\n")
            seal=sha256((p.name+" "+sha256(p.read_bytes()).hexdigest()+"\n").encode()).hexdigest()
            self.assertEqual(authenticated_streams(root,seal),[p])
            p.unlink()
            with self.assertRaisesRegex(ValueError,"inventory"):
                authenticated_streams(root,seal)
