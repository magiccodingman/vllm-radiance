import unittest
from dense_layer2_mlp_live import STOCK, certificate, check_parts


class Readback(unittest.TestCase):
    def test_noop_and_apply(self):
        plan=certificate()
        for wave,rows in enumerate((2164,2164,2164,2168,2292,2292)):
            stock=plan["packed_inputs_and_outputs"][0][wave][1]
            peer,stock_focal=STOCK[rows]
            canon=plan["canonical"]
            check_parts("noop",rows,peer,stock_focal,stock,stock,canon)
            expected=stock_focal if rows==2168 else canon
            check_parts("apply",rows,peer,expected,stock,stock,canon)
            for p,f in [(peer,"corrupt focal"),("corrupt peer",expected)]:
                with self.assertRaises(ValueError):
                    check_parts("apply",rows,p,f,stock,stock,canon)
            if rows==2168:
                for focal,full in [(canon,stock),(stock_focal,"corrupt packed")]:
                    with self.assertRaises(ValueError):
                        check_parts("apply",rows,peer,focal,full,stock,canon)
