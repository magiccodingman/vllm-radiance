from pathlib import Path
import hashlib
p = Path("cudagraph_utils.py")
src = p.read_text()
assert hashlib.sha256(src.encode()).hexdigest() == "ea3a11353d004baa278570a4bebb9d9ed543d867df9a8d0bba1610500a0c457d"
old = """                        graph = torch.cuda.CUDAGraph()"""
new = old + """
                        if (type(self) is ModelCudaGraphManager
                                and desc.cg_mode == CUDAGraphMode.FULL
                                and desc.num_tokens in (4, 8)
                                and desc.uniform_token_count == 4
                                and desc.num_ubatches == 1 and desc.num_active_loras == 0
                                and self._capture_mem_samples is None):
                            import ctypes
                            def dump_template(g, n=desc.num_tokens):
                                fn = ctypes.CDLL("libamdhip64.so.7").hipGraphDebugDotPrint
                                fn.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint)
                                fn.restype = ctypes.c_int
                                rank = torch.distributed.get_rank()
                                path = f"/tmp/ie027-{rank}-{n}.dot"
                                rc = fn(g.raw_cuda_graph(), path.encode(), 4)
                                if n == 4 and rc == 0:
                                    self._ie_measure = (desc, _ie_marks(g.raw_cuda_graph(),path,rank))
                                    self._ie_step = 0
                                logger.info("IE027 graph export rank=%d n=%d rc=%d", rank, n, rc)
                            graph.register_capture_end_hook(dump_template)"""
assert src.count(old) == 1
replay = "        self.graphs[desc].replay()"
assert src.count(replay)==1
out = src.replace(old, new).replace(replay, """        if hasattr(self, "_ie_measure") and self._ie_measure[0] == desc:
            self._ie_measure[1](self._ie_step)
            self._ie_step += 1
""" + replay) + "\n\n" + Path("markers.py").read_text()
compile(out, "observe.py", "exec")
Path("observe.py").write_text(out)
