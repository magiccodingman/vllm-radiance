"""IE027 experimental image only. Preserve native sparse launch geometry per owner."""
from hashlib import sha256
from pathlib import Path
import sysconfig

PIN = "d035b321ae01586d999b4e65b265560bf90d0c2c019383badc69385638ead928"
ANCHOR = "        qsa_sparse_paged_attention(\n"
SPLIT = '''        from vllm.radiance_mixed4 import active
        width = active(num_tokens)
        if width in (1, 4) and self.kv_cache_dtype in ("fp8", "fp8_e4m3"):
            from vllm.logger import init_logger
            init_logger(__name__).info_once("IE027 mixed QSA rows=%d width=%d kvheads=%d", num_tokens, width, key_cache.shape[2])
            for part in (slice(0, width), slice(width, num_tokens)):
                qsa_sparse_paged_attention(
                    query[part], key_cache, value_cache, logical_indices[part],
                    attn_metadata.block_table, token_to_req[part], output[part],
                )
            return output

'''


def patch(data):
    if sha256(data).hexdigest() != PIN or data.count(ANCHOR.encode()) != 1:
        raise ValueError("unexpected AMD QSA implementation")
    src = data.decode().replace(ANCHOR, SPLIT + ANCHOR)
    compile(src, "qsa.py", "exec")
    return src


if __name__ == "__main__":
    path = Path(sysconfig.get_path("purelib")) / "vllm/models/qwen4_exp/amd/qsa.py"
    path.write_text(patch(path.read_bytes()))
