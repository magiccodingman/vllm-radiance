"""Reuse the passive HC trace at layer 4 without arming a second replay."""
from pathlib import Path
import sys


def replace(path, old, new):
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError(f"ambiguous trace anchor in {path}")
    source = source.replace(old, new, 1)
    compile(source, str(path), "exec")
    path.write_text(source)


root = Path(sys.argv[1])
replace(root / "passive_hc.py",
        '''    event = getattr(context, "radiance_hc_event", None)
    if event is None:
        return''',
        '''    event = getattr(context, "radiance_hc_event", None)
    if event is None:
        event = getattr(context, "radiance_hc4_event", None)
        if event is None:
            return
        boundary = "hc4:" + boundary''')
replace(root / "model.py",
        '''        if prev_block_output is not None and prev_injection is not None:
            hidden_states, block_input, injection = attn_hc.combine_and_mix(
                hidden_states, prev_block_output, prev_injection
            )
        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)''',
        '''        hc4_context = None
        if self.layer_idx == 4:
            from passive_hc import record
            from vllm.forward_context import get_forward_context
            hc4_context = get_forward_context()
            hc4_context.radiance_hc4_event = getattr(
                hc4_context, "radiance_oracle_downstream", None
            )
            record("residual", hidden_states)
            record("preceding-layer-output", prev_block_output)
            record("injection", prev_injection)
        try:
            if prev_block_output is not None and prev_injection is not None:
                hidden_states, block_input, injection = attn_hc.combine_and_mix(
                    hidden_states, prev_block_output, prev_injection
                )
            else:
                if hc4_context is not None:
                    record("dispatch", route="mix-without-pending-combine")
                hidden_states, block_input, injection = attn_hc.mix(hidden_states)
            if hc4_context is not None:
                record("result-residual", hidden_states)
                record("result-attention-input", block_input)
                record("result-injection", injection)
        finally:
            if hc4_context is not None:
                hc4_context.radiance_hc4_event = None''')
