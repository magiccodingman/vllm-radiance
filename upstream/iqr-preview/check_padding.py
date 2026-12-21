"""Exercise vLLM padding at the TP1 block boundary without allocating a model."""

from unittest.mock import patch

import torch
from vllm_iqr import IQ5RBlock


class Router:
    def select_experts(self, hidden_states, router_logits):
        return torch.tensor([[1.0], [float("nan")]]), torch.tensor([[3], [-1]])


class Experts:
    def forward_modular(self, x, probs, ids):
        assert ids.tolist() == [[3], [0]]
        assert probs.tolist() == [[1.0], [0.0]]
        return torch.tensor([[2.0], [float("nan")]])


block = IQ5RBlock.__new__(IQ5RBlock)
torch.nn.Module.__init__(block)
block.router = Router()
block.experts = Experts()
block.ffn_gate_inp = block.ffn_gate_shexp = torch.ones(1, 1)
block.gate_up = lambda x: torch.zeros(2, 2)
block.down = lambda x: x
with patch(
    "vllm.model_executor.layers.fused_moe.router.base_router.get_moe_padding_mask",
    return_value=torch.tensor([False, True]),
):
    assert block(torch.ones(2, 1)).tolist() == [[2.0], [0.0]]
print("mixed padding passed")
