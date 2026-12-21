"""Optional lossy, bounded NVFP4 to GGZ14/Radiance MXFP4 W4A8 experiment."""

import radiance_mxfp4 as mx
import torch
from radiance_nvfp4 import quant_mxfp4, unpack_e2m1
from vllm.model_executor.kernels.linear.mxfp4.base import MxFp4LinearLayerConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Dynamic


def convert(layer):
    if not mx.ENABLED or mx.MIN_M != 0 or layer.offsets is not None:
        raise ValueError("MX experiment requires NVFP4 and native W4A8")
    kernel = mx.kernel_class()(MxFp4LinearLayerConfig(kMxfp4Dynamic))
    q, s = layer.codes, layer.scales
    n, half = q.shape
    scales = torch.empty(n, half // 16, dtype=torch.uint8, device=q.device)
    stats = torch.zeros(2, device=q.device, dtype=torch.float32)
    for i in range(0, n, 512):
        a = slice(i, i + 512)
        w = (unpack_e2m1(q[a]).view(-1, 16) * s[a].reshape(-1, 1)).view(-1, half * 2)
        codes, e, err = quant_mxfp4(w)
        q[a].copy_(codes)
        scales[a].copy_(e)
        stats[0] += err
        stats[1] += w.square().sum()
    del layer.codes, layer.scales
    layer.weight = torch.nn.Parameter(q, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scales, requires_grad=False)
    kernel.process_weights_after_loading(layer)
    if layer.radiance_wref.numel() == 1:
        raise RuntimeError("MX fallback")
    layer.mx_kernel = kernel
    return stats
