from pathlib import Path
from hashlib import sha256
import sysconfig

p = Path(sysconfig.get_path("purelib")) / "vllm/v1/worker/gpu/spec_decode/rejection_sampler.py"
data = p.read_bytes()
if sha256(data).hexdigest() != "65a0596c5f4d84730e01f7218f67fdcf0618ff1fcd380be66ab5653123d61cb4":
    raise ValueError("unreviewed rejection sampler")
s = data.decode()
point = "        processed_logits = self.sampler.apply_sampling_params("
assert s.count(point) == 1
s = s.replace("class RejectionSampler:", '''from os import getenv as _draw_env
from vllm.logger import init_logger as _draw_logger
_draw_log = _draw_logger(__name__)
_target_draw = _draw_env("RADIANCE_TARGET_DRAW") == "1"


class RejectionSampler:''').replace(point, '''        if (
            _target_draw and self.num_speculative_steps == 3
            and not self.enable_adaptive_verification and not self.use_block_verification
            and not self.fly_window_size and self.synthetic_conditional_rates is None
            and self.watermark_key is None and self.sampler.trace_replay_state is None
            and type(self.sampler) is Sampler
            and not self.sampler.use_flashinfer and not self.sampler.use_xpu_sampler
            and np.any(self.sampler.sampling_states.temperature.np[idx_mapping_np] > 0)
        ):
            from .target_draw import pack
            _draw_log.info_once("Radiance target-draw verification active")
            draws, processed = self.sampler.sample(
                logits, expanded_idx_mapping, idx_mapping, idx_mapping_np,
                pos, draft_sampled, expanded_local_pos, seq_lens_upper_bound_np,
                return_logprobs=True,
            )
            tokens, counts = pack(draws, draft_sampled, cu_num_logits)
            return processed, tokens, counts

''' + point)
compile(s, str(p), "exec")
p.with_name("target_draw.py").write_bytes(Path("/tmp/target_draw.py").read_bytes())
p.write_text(s)
