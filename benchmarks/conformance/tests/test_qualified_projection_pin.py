from types import SimpleNamespace

import pytest

from qwen_r9700_lab.diagnostic_contract import DiagnosticError
from qwen_r9700_lab.qualified_projection_pin import project_frozen_prefill


def test_pinned_projection_rejects_unsupported_shape_before_loading_native_library():
    torch = pytest.importorskip("torch")
    unknown = SimpleNamespace()
    with pytest.raises(DiagnosticError, match="descriptor"):
        project_frozen_prefill(unknown, torch.zeros((1418, 2048), dtype=torch.bfloat16))
