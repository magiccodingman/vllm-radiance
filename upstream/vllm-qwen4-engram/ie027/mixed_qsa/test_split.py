"""CPU checks for ownership, output view writes and fallthrough."""
from types import SimpleNamespace
from unittest.mock import patch as mock_modules
from array import array
import sys
from pathlib import Path
import install

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mixed4"))
import mixed4

def test_split():
    logger = SimpleNamespace(init_logger=lambda _: SimpleNamespace(info_once=lambda *args: None))
    modules = {"vllm.radiance_mixed4": mixed4, "vllm.logger": logger}
    table = object()
    key = SimpleNamespace(shape=(20, 16, 1))
    value = object()
    calls = []

    def launch(q, k, v, indices, blocks, owners, out):
        assert k is key and v is value and blocks is table
        assert indices == [100 + i for i in q]
        assert owners == [int(i >= width) for i in q]
        calls.append(len(q))
        for j, token in enumerate(q):
            out[j] = token + 1

    ns = dict(__name__=__name__, key_cache=key, value_cache=value,
              attn_metadata=SimpleNamespace(block_table=table),
              qsa_sparse_paged_attention=launch)
    exec("def run(self, num_tokens, query, logical_indices, token_to_req, output):\n" +
         install.SPLIT + "        return None\n", ns)
    with mock_modules.dict(sys.modules, modules), mock_modules.object(mixed4, "_ENABLED", True):
        for width in (1, 4):
            n = width + 55
            batch = SimpleNamespace(num_tokens=n, num_tokens_after_padding=n, num_reqs=2,
                num_reqs_after_padding=2, num_draft_tokens=width-1, has_prefill=True,
                is_prefilling_np=[False, True], query_start_loc_np=[0,width,n],
                cu_num_logits_np=[0,width,width+1], req_ids=["a","b"])
            for mode, dtype in [("NONE","fp8"), ("NONE","fp8_e4m3"), ("FULL","fp8"), ("NONE","bf16")]:
                calls.clear()
                out = memoryview(array("i", [0]*(n+1)))
                with mixed4.scope(batch, mode):
                    result = ns["run"](SimpleNamespace(kv_cache_dtype=dtype), n, list(range(n)),
                        list(range(100,100+n)), [0]*width+[1]*55, out)
                if mode == "NONE" and dtype != "bf16":
                    assert calls == [width,55] and result is out
                    assert list(out) == list(range(1,n+1))+[0]
                else:
                    assert result is None and not calls

if __name__ == "__main__":
    test_split()
