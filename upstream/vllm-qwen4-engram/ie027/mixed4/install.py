from hashlib import sha256
from pathlib import Path
import sysconfig

root = Path(sysconfig.get_path("purelib")) / "vllm"


def update(path, digest, point, replacement):
    path = root / path
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest or data.decode().count(point) != 1:
        raise ValueError(path)
    src = data.decode().replace(point, replacement)
    compile(src, str(path), "exec")
    path.write_text(src)


(root / "radiance_mixed4.py").write_bytes(Path("/tmp/mixed4.py").read_bytes())
point = "        with (projection_scope(input_batch, batch_desc.cg_mode.name),"
update("v1/worker/gpu/model_runner.py",
       "b5bde6b2a7f3db9bc9be6b8406907bd5c95d092d9a585c62cdb61c58fcf15a57",
       point, """        from vllm.radiance_mixed4 import scope as mixed4_scope
        with (mixed4_scope(input_batch, batch_desc.cg_mode.name),
              projection_scope(input_batch, batch_desc.cg_mode.name),""")
point = "    use_skinny_n5to8 = ("
update("model_executor/layers/utils.py",
       "441366cbb7abbcdbfd22ab2ad3e221f29c56ca12a2009e7fe7a5671414f87f31",
       point, """    from vllm.radiance_mixed4 import active
    width = active(n)
    if (
        _RADIANCE_GROUP4 and width and envs.VLLM_ROCM_USE_SKINNY_GEMM
        and on_rdna4() and x.dim() == 2 and x.is_contiguous()
        and k % 32 == 0 and m > 8 and bias is None
        and x.dtype == weight.dtype == torch.bfloat16
        and skinny_operands_compatible and lmhead_skinny_guard_permits(weight, width)
    ):
        logger.info_once("Radiance mixed4 linear rows=%d width=%d", n, width)
        return torch.cat((rocm_unquantized_gemm_impl(x[:width], weight),
                          rocm_unquantized_gemm_impl(x[width:], weight)), dim=0)

""" + point)
