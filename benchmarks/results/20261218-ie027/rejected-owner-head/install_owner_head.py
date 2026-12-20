"""Opt-in Qwen4 TP2 per-request vocabulary projection on the pinned V2 runner."""
from hashlib import sha256
from pathlib import Path
import sysconfig

PIN = "b5bde6b2a7f3db9bc9be6b8406907bd5c95d092d9a585c62cdb61c58fcf15a57"
ANCHOR = "            logits = self.model_state.compute_sample_logits(sample_hidden_states)"
HOOK = """            if _radiance_owner_head and len(input_batch.req_ids) == 2:
                logits = _radiance_project_pair(self, input_batch, sample_hidden_states)
            else:
                logits = self.model_state.compute_sample_logits(sample_hidden_states)"""
HELPER = '''
from os import getenv as _radiance_head_env

_radiance_owner_head = _radiance_head_env("RADIANCE_QWEN4_OWNER_HEAD") == "1"


def _radiance_project_pair(runner, batch, states):
    """Keep each owner's native verification width before the native sampler."""
    cfg = runner.parallel_config
    if (cfg.tensor_parallel_size != 2 or cfg.pipeline_parallel_size != 1
            or cfg.data_parallel_size != 1 or cfg.enable_batch_sharded_sampling
            or runner.vocab_size != 248320 or states.ndim != 2
            or states.shape[1] != 2048 or states.dtype != torch.bfloat16
            or "Qwen4MoeForConditionalGeneration" not in runner.model_config.architectures):
        raise ValueError("unsupported Qwen4 paired head descriptor")
    offsets = tuple(map(int, batch.cu_num_logits_np))
    if (len(offsets) != 3 or offsets[0] != 0 or offsets[2] != len(states)
            or len(batch.req_ids) != 2 or batch.req_ids[0] == batch.req_ids[1]
            or not 1 <= offsets[1] <= 4 or not 1 <= offsets[2] - offsets[1] <= 4):
        raise ValueError("unsupported paired vocabulary ownership")
    # All TP ranks use the same host metadata. Preserve both native collectives
    # in owner order, then restore the sampler's original contiguous layout.
    project = runner.model_state.compute_sample_logits
    split = offsets[1]
    return torch.cat((project(states[:split]), project(states[split:])), dim=0)


'''


def patch(data):
    if sha256(data).hexdigest() != PIN:
        raise ValueError("unexpected runner source")
    text = data.decode()
    anchor = "class GPUModelRunner(LoRAModelRunnerMixin):"
    if text.count(ANCHOR) != 1 or text.count(anchor) != 1:
        raise ValueError("unexpected runner boundary")
    text = text.replace(ANCHOR, HOOK).replace(anchor, HELPER + anchor)
    compile(text, "model_runner.py", "exec")
    return text


if __name__ == "__main__":
    path = Path(sysconfig.get_path("purelib")) / "vllm/v1/worker/gpu/model_runner.py"
    path.write_text(patch(path.read_bytes()))
