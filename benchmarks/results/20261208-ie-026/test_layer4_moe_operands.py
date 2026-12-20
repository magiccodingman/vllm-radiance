"""CPU validation of authenticated TP2 layer-four MoE branch admission."""

import tempfile
import unittest
from pathlib import Path
import json

from verify_layer0_moe_operands import LAYER4_STAGES, verify_layer4_groups


def panel():
    groups = []
    for rows in [2164, 2164, 2164, 2168, 2292, 2292]:
        groups.append({stage: dict(rank=0, rows=rows, dtype="torch.bfloat16", row_shape=[width],
                                   focal_start=rows - 2164) for stage, width in LAYER4_STAGES.items()})
    return groups


class MoEPanel(unittest.TestCase):
    def test_schedule_and_rejections(self):
        self.assertEqual(verify_layer4_groups(panel(), 0)[4:], [2292, 2292])
        for stage, field, value in (("shared-gate", "rank", 1), ("router-input", "focal_start", 0),
                                    ("router", "row_shape", [512]), ("shared-output", "dtype", "torch.float16"),
                                    ("final-output", "rows", 2164)):
            with self.subTest(stage=stage, field=field):
                sample = panel()
                sample[5][stage][field] = value
                with self.assertRaises(ValueError):
                    verify_layer4_groups(sample, 0)
        sample = panel()
        del sample[0]["experts-output"]
        with self.assertRaisesRegex(ValueError, "stages"):
            verify_layer4_groups(sample, 0)


class MoEWeights(unittest.TestCase):
    def test_checkpoint_column_shard_and_rank_custody(self):
        import torch
        from safetensors.torch import save_file
        from replay_layer0_moe_projections import digest, load_weight

        key = "model.language_model.layers.4.mlp.shared_expert.down_proj.weight"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            file = "fixture.safetensors"
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {key: file}}))
            weight = torch.zeros(2048, 512, dtype=torch.bfloat16)
            weight[:, 256:] = 3
            save_file({key: weight}, root / file)
            for rank in (0, 1):
                expected = weight[:, rank * 256:(rank + 1) * 256].contiguous()
                receipt = dict(rank=rank, stage="shared-down_proj", dtype="torch.bfloat16",
                               shape=[2048, 256], stride=[256, 1], sha256=digest(expected))
                output, layout = load_weight(root, receipt, "shared-down_proj", rank, layer=4)
                self.assertTrue(torch.equal(output, expected))
                self.assertEqual(layout, "tp2-input-columns")
                with self.assertRaisesRegex(ValueError, "receipt"):
                    load_weight(root, receipt, "shared-down_proj", 1-rank, layer=4)
                with self.assertRaisesRegex(ValueError, "does not reproduce"):
                    load_weight(root, dict(receipt, sha256="0"*64), "shared-down_proj", rank, layer=4)
                with self.assertRaisesRegex(ValueError, "shape mismatch"):
                    load_weight(root, dict(receipt, shape=[2048, 512]), "shared-down_proj", rank, layer=4)


if __name__ == "__main__":
    unittest.main()
