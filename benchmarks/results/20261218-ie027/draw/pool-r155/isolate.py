from pathlib import Path
import hashlib
p = Path("cudagraph_utils.py")
src = p.read_text()
assert hashlib.sha256(src.encode()).hexdigest() == "ea3a11353d004baa278570a4bebb9d9ed543d867df9a8d0bba1610500a0c457d"
old = """                        with (
                            capture_pool(self.pool, self.vllm_config) as pool,"""
new = """                        selected_pool = self.pool
                        if (type(self) is ModelCudaGraphManager
                                and desc.cg_mode == CUDAGraphMode.FULL
                                and desc.num_tokens == 4 and desc.num_reqs == 1
                                and desc.num_ubatches == 1 and desc.num_active_loras == 0
                                and self._capture_mem_samples is None
                                and not self.vllm_config.use_cumem_cudagraph_pool):
                            selected_pool = current_platform.graph_pool_handle()
                            assert selected_pool != self.pool
                            logger.info("IE027 isolated target pool %s", desc)
                        with (
                            capture_pool(selected_pool, self.vllm_config) as pool,"""
assert src.count(old) == 1
out = src.replace(old, new)
compile(out, "isolated.py", "exec")
Path("isolated.py").write_text(out)
