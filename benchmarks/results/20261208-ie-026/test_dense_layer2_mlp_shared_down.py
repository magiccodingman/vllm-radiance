import json
from pathlib import Path
import unittest
from dense_layer2_shared_reference import controls, ROWS, SITE


class SharedDownGates(unittest.TestCase):
    def test_exact_shard_input_and_packed_stock_required(self):
        cert=json.loads(Path(__file__).with_name("a12-dense-layer2-moe-certificate.json").read_bytes())
        for rank in range(2):
            plan=cert["sites"][SITE][str(rank)]
            for wave,rows in enumerate(ROWS):
                receipt=[plan["weight"],*plan["packed"][wave]]
                self.assertFalse(controls(plan,rank,wave,rows,rows-2164,"noop",receipt))
                self.assertEqual(controls(plan,rank,wave,rows,rows-2164,"apply",receipt),wave!=3)
                for index in range(3):
                    corrupt=receipt.copy()
                    corrupt[index]="wrong"
                    with self.assertRaises(ValueError):
                        controls(plan,rank,wave,rows,rows-2164,"apply",corrupt)
                with self.assertRaises(ValueError):
                    controls(plan,1-rank,wave,rows,rows-2164,"apply",receipt)
