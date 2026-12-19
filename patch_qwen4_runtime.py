"""Enforce the integrated wheel contract before accepting any 0.35 image."""
from pathlib import Path
import sysconfig

from patch_lfm3_backport import apply_native_precision


def main():
    site = Path(sysconfig.get_paths()["purelib"])
    root = site / "vllm"
    for relative, marker in (
        ("model_executor/models/registry.py", '"Qwen4MoeForConditionalGeneration"'),
        ("renderers/registry.py", '"Qwen4Renderer"'),
        ("tokenizers/registry.py", '"qwen4"'),
        ("tool_parsers/__init__.py", '"qwen4"'),
        ("reasoning/__init__.py", '"qwen4"'),
        ("models/qwen4_exp/common/ngram_embedding.py", "def _registered_host_table("),
        ("models/qwen4_exp/common/ngram_embedding.py", "not current_platform.is_cuda_alike()"),
        ("models/qwen4_exp/amd/model.py", "aux_taps"),
        ("models/qwen4_exp/nvidia/ngram_embedding.py", "fs_io_C.batch_read_spans"),
    ):
        if marker not in (root / relative).read_text():
            raise RuntimeError(f"Missing {marker} in {relative}. Rebuild the integrated wheel.")
    apply_native_precision(site)


if __name__ == "__main__":
    main()
