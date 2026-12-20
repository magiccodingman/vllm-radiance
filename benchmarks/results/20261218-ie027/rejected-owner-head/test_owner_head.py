"""CPU checks of native per-owner shape and output order."""
from types import SimpleNamespace as NS
import unittest
import torch
from install_owner_head import HELPER, patch


class Pair(unittest.TestCase):
    def setUp(self):
        scope = {"torch": torch}
        exec(HELPER, scope)
        self.run_pair = scope["_radiance_project_pair"]
        self.calls = []

        def project(x):
            self.calls.append(len(x))
            return x[:, :2] + len(x)

        self.runner = NS(vocab_size=248320, model_state=NS(compute_sample_logits=project),
                         model_config=NS(architectures=["Qwen4MoeForConditionalGeneration"]),
                         parallel_config=NS(tensor_parallel_size=2, pipeline_parallel_size=1,
                                            data_parallel_size=1, enable_batch_sharded_sampling=False))
        self.batch = NS(req_ids=["a", "b"], cu_num_logits_np=[0, 4, 5])
        self.x = torch.arange(8, dtype=torch.bfloat16)[:, None].expand(8, 2048).contiguous()

    def test_native_order(self):
        for first in range(1, 5):
            for second in range(1, 5):
                end = first + second
                self.batch.cu_num_logits_np = [0, first, end]
                y = self.run_pair(self.runner, self.batch, self.x[:end])
                self.assertEqual(self.calls[-2:], [first, second])
                self.assertEqual(y[:, 0].tolist(), [i + (first if i < first else second)
                                                    for i in range(end)])

    def test_rejects_bad_offsets_and_owners_before_collective(self):
        for spans in ([0, 0, 5], [1, 4, 5], [0, 3, 4], [0, 5, 5], [0, 4]):
            self.batch.cu_num_logits_np = spans
            with self.assertRaises(ValueError):
                self.run_pair(self.runner, self.batch, self.x[:5])
        self.batch.cu_num_logits_np = [0, 4, 5]
        self.batch.req_ids = ["a", "a"]
        with self.assertRaises(ValueError):
            self.run_pair(self.runner, self.batch, self.x[:5])
        self.assertFalse(self.calls)

    def test_incompatible(self):
        self.runner.parallel_config.enable_batch_sharded_sampling = True
        with self.assertRaises(ValueError):
            self.run_pair(self.runner, self.batch, self.x[:5])
        with self.assertRaises(ValueError):
            patch(b"changed")
        self.assertFalse(self.calls)


if __name__ == "__main__":
    unittest.main()
