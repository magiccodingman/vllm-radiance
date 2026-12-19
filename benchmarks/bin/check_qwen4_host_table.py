"""CPU ownership and fallback checks for the installed Engram host allocator.

The runtime calls are mocked. Physical pinning and UVA reads require test_ple.
"""
import gc
import unittest
from unittest.mock import Mock, patch

import torch
from vllm.models.qwen4_exp.common import ngram_embedding as ng


class HostTableTest(unittest.TestCase):
    def setUp(self):
        self.runtime = Mock()
        self.runtime.cudaHostRegister.return_value = 0
        self.runtime.cudaHostUnregister.return_value = 0
        self.platform = Mock()
        self.platform.is_cuda_alike.return_value = True
        self.platform.is_cuda.return_value = False
        for ctx in (patch.object(ng, "current_platform", self.platform),
                    patch.object(ng, "CudaRTLibrary", return_value=self.runtime)):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_exact_bytes_and_last_view(self):
        with patch.object(torch.Tensor, "is_pinned", return_value=True):
            table = ng._registered_host_table(13, 128, torch.bfloat16)
        ptr = table.data_ptr()
        self.runtime.cudaHostRegister.assert_called_once_with(ptr, 13 * 128 * 2)
        view = table[1:]
        del table
        gc.collect()
        self.runtime.cudaHostUnregister.assert_not_called()
        del view
        gc.collect()
        self.runtime.cudaHostUnregister.assert_called_once_with(ptr)

    def test_failed_registration(self):
        self.runtime.cudaHostRegister.return_value = 1
        self.assertIsNone(ng._registered_host_table(13, 128, torch.bfloat16))
        self.runtime.cudaGetLastError.assert_called_once()
        self.runtime.cudaHostUnregister.assert_not_called()

    def test_private_copy_rejected(self):
        with patch.object(torch.Tensor, "is_pinned", return_value=False):
            self.assertIsNone(ng._registered_host_table(13, 128, torch.bfloat16))
        gc.collect()
        self.runtime.cudaHostUnregister.assert_called_once()

    def test_skip_empty_or_unsupported(self):
        self.assertIsNone(ng._registered_host_table(0, 128, torch.bfloat16))
        self.platform.is_cuda_alike.return_value = False
        self.assertIsNone(ng._registered_host_table(13, 128, torch.bfloat16))
        self.runtime.cudaHostRegister.assert_not_called()


if __name__ == "__main__":
    unittest.main()
