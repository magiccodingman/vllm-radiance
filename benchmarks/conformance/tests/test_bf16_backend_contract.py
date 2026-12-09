import pytest

from qwen_r9700_lab.bf16_backend_contract import Arithmetic, CertifiedArithmetic, Descriptor, Schedule


@pytest.mark.parametrize("mode", list(Arithmetic))
def test_contract_is_independent_of_rows(mode):
    descriptor = Descriptor(mode, 256, 8192)
    for rows in (1, 2, 4, 8, 32, 128, 256, 512, 1418):
        expected = rows * 256 * 64 * 20 if mode is Arithmetic.EXACT_TILED else 0
        assert descriptor.workspace_bytes(rows) == expected
    assert descriptor.rejection_word == (0x7FC0 if mode.name.startswith("EXACT") else None)


def test_invalid_policy_shape_and_workspace_reject():
    with pytest.raises(ValueError, match="explicit arithmetic"):
        Descriptor("auto", 256, 8192)
    with pytest.raises(ValueError, match="dimensions"):
        Descriptor(Arithmetic.DUAL, 129, 8192)
    descriptor = Descriptor(Arithmetic.EXACT_TILED, 2048, 8192)
    with pytest.raises(ValueError, match="512 MiB"):
        descriptor.workspace_bytes(1418)
    for rows in (0, 1419, True):
        with pytest.raises(ValueError, match="experimental range"):
            descriptor.workspace_bytes(rows)


def test_schedule_admission_is_explicit_and_hc_scoped():
    Descriptor(Arithmetic.GROUP2, 256, 8192).validate_schedule(Schedule.HC_K128_ALIGNED)
    for descriptor in (
        Descriptor(Arithmetic.DUAL, 256, 8192),
        Descriptor(Arithmetic.GROUP2, 128, 8192),
        Descriptor(Arithmetic.GROUP2, 256, 2048),
    ):
        with pytest.raises(ValueError, match="schedule outside"):
            descriptor.validate_schedule(Schedule.HC_K128_ALIGNED)

@pytest.mark.parametrize("arithmetic,metadata", [(CertifiedArithmetic.STAGED, 24), (CertifiedArithmetic.SPARSE, 32)])
def test_certified_workspace_and_capacity(arithmetic, metadata):
    descriptor = Descriptor(arithmetic, 6144, 2048, extend_fallback=True)
    assert descriptor.rejection_word == 0x7FC0
    assert descriptor.certified_capacity(1424) == (1424 * 6144) // 16
    assert descriptor.workspace_bytes(1424) == (
        (1424 + 6144) * (3 * 2048 + metadata) + 8 * 1424 * 6144
        + 4 * descriptor.certified_capacity(1424) + 4
    )
    with pytest.raises(ValueError, match="schedule outside"):
        descriptor.validate_schedule(Schedule.HC_K128_ALIGNED)


def test_compact_workspace_contains_only_one_center_and_tile_shifts():
    rows, cols = 1424, 6144
    ordinary = Descriptor(CertifiedArithmetic.STAGED, cols, 2048)
    compact = Descriptor(CertifiedArithmetic.COMPACT, cols, 2048)
    assert ordinary.workspace_bytes(rows) - compact.workspace_bytes(rows) == (
        4 * rows * cols - ((rows + 31) // 32) * (cols // 64)
    )
    assert compact.certified_capacity(rows) == ordinary.certified_capacity(rows)
    assert compact.rejection_word == ordinary.rejection_word


def test_certified_rejects_unqualified_settings_before_allocation():
    with pytest.raises(ValueError, match="dimensions"):
        Descriptor(CertifiedArithmetic.STAGED, 128, 4096)
    with pytest.raises(ValueError, match="fallback settings"):
        Descriptor(Arithmetic.GROUP2, 256, 8192, extend_fallback=True)
    with pytest.raises(ValueError, match="fallback capacity"):
        Descriptor(CertifiedArithmetic.SPARSE, 64, 2048, fallback_capacity=True)
    descriptor = Descriptor(CertifiedArithmetic.SPARSE, 64, 2048, fallback_capacity=65)
    with pytest.raises(ValueError, match="fallback capacity"):
        descriptor.workspace_bytes(1)
    with pytest.raises(ValueError, match="certified experimental range"):
        descriptor.workspace_bytes(1425)
