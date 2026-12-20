from pathlib import Path
from hashlib import sha256
s=Path("original.py").read_text()
assert sha256(s.encode()).hexdigest()=="29b9a8059499896afac61d805905fa3c2527ae0d786a06ec293301c94631c59d"
start="        # 1.2: Process the remaining part"
end="        query_spec, key_spec, value_spec = self.rearrange_mixed_qkv(mixed_qkv_spec)"
assert s.count(start)==s.count(end)==1
s=s.replace(start,'''        from vllm.radiance_mixed4 import active as mix_width
        shadow = None
        if (mix_width(num_actual_tokens) == 1 and spec_sequence_masks is None
                and any(f".layers.{i}." in "." + self.prefix for i in (0, 1, 2))):
            idx = non_spec_state_indices_tensor[:1]
            assert idx.shape == (1,) and 0 < idx.item() < conv_state.shape[0]
            state = conv_state.index_select(0, idx)
            assert state.numel() < 262144
            scratch = torch.empty_like(state.expand(2, -1, -1), memory_format=torch.contiguous_format)
            scratch[1:].copy_(state)
            shadow = causal_conv1d_update(
                mixed_qkv_non_spec[:1].clone(), scratch, conv_weights,
                self.conv1d.bias, self.activation,
                conv_state_indices=torch.ones_like(idx), validate_data=True,
            )
''' + start)
s=s.replace(end,'''        if shadow is not None:
            diffs = (mixed_qkv_non_spec[:1] != shadow).sum().item()
            state_diffs = (conv_state.index_select(0, idx) != scratch[1:]).sum().item()
            logger.info("IE027 conv rank=%d site=%s rows=%d decodes=%d prefills=%d out=%d state=%d",
                torch.distributed.get_rank(), self.prefix, num_actual_tokens,
                attn_metadata.num_decodes, attn_metadata.num_prefills, diffs, state_diffs)
''' + end)
compile(s,"qwen_gdn_linear_attn.py","exec")
Path("qwen_gdn_linear_attn.py").write_text(s)
