from types import SimpleNamespace
import unittest
from unittest.mock import patch
from dense_layer2_mlp_operands import BYTES, ROWS, descriptor, capture
from stage_dense_layer2_mlp_operands import stage


class OperandCapture(unittest.TestCase):
    def test_layout(self):
        x = SimpleNamespace(shape=(2168,256),stride=lambda:(256,1),dtype="torch.bfloat16")
        descriptor(x,2168,256)
        x.stride=lambda:(1,2168)
        with self.assertRaises(ValueError):
            descriptor(x,2168,256)
        self.assertEqual(BYTES,2*sum(ROWS)*8448*2)

    def test_source_and_disabled_boundary(self):
        with self.assertRaises(ValueError):
            stage(b"wrong source")
        with patch.dict("os.environ",RADIANCE_GROUPED_OBSERVER_DIR="/absent-diagnostic"):
            capture(None,None,None,None)
