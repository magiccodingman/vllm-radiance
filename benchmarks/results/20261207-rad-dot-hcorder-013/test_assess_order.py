import pytest
from assess_order import linked_kernels


def test_kernel_correlation_requires_launch_inside_native_scope():
    scope = dict(name="radiance_stock_hc_down", ph="X", cat="user_annotation", ts=1, dur=3)
    api = dict(name="hipLaunchKernel", cat="cuda_runtime", ph="X", ts=2,
               args={"correlation": 8})
    kernel = dict(name="gemm", cat="kernel", args={"correlation": 8})
    assert linked_kernels([scope, api, kernel])["kernels"][0]["launch_api"]["name"] == "hipLaunchKernel"
    assert linked_kernels([scope, dict(api, ts=5), kernel])["kernels"][0]["launch_api"] is None
    with pytest.raises(ValueError, match="unique"):
        linked_kernels([api, kernel])
