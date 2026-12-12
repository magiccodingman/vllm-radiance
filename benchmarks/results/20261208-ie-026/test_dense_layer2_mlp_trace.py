import unittest

from assess_dense_layer2_mlp_trace import ROWS, summarize


class FullHistory(unittest.TestCase):
    @staticmethod
    def events():
        return [dict(rows=rows,rank=0,stage="input",history=[
            dict(start=i,stop=min(i+64,2164),sha256="1" if w>=4 and i==128 else "0")
            for i in range(0,2164,64)]) for w,rows in enumerate(ROWS)]

    def test_disjoint_row_change_and_repeat(self):
        records=self.events()
        self.assertEqual(summarize(records,("input",),0)["4"]["input"],[2])
        records[-1]["history"][0]["sha256"]="different"
        with self.assertRaisesRegex(ValueError,"mixed repeat"):
            summarize(records,("input",),0)

    def test_missing_tail(self):
        records=self.events()
        records[2]["history"].pop()
        with self.assertRaisesRegex(ValueError,"full focal"):
            summarize(records,("input",),0)
