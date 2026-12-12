"""CPU checks for same-host decode-window hardware telemetry."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "bin"))
from telemetry import decode_clock_samples, r9700_clock_inputs, sample_r9700_clocks


def device(root, address, device_id="0x7551"):
    base = root / address
    hwmon = base / "hwmon" / "hwmon8"
    hwmon.mkdir(parents=True)
    (base / "vendor").write_text("0x1002")
    (base / "device").write_text(device_id)
    for index, name in enumerate(("sclk", "mclk"), 1):
        (hwmon / f"freq{index}_label").write_text(name)
        (hwmon / f"freq{index}_input").write_text(str(index * 1000000))
    return hwmon


def test_sample_uses_physical_addresses_and_driver_units(tmp_path):
    addresses = ["0000:03:00.0", "0000:06:00.0"]
    for pci in addresses:
        device(tmp_path, pci)
    sample = sample_r9700_clocks(r9700_clock_inputs(addresses, pci_root=tmp_path))
    assert sample["begin_monotonic_s"] <= sample["end_monotonic_s"]
    assert sample["hz"] == {pci: {"sclk": 1000000, "mclk": 2000000} for pci in addresses}


def test_refuses_integrated_gpu_missing_sensor_and_duplicate(tmp_path):
    pci = "0000:03:00.0"
    other = "0000:7e:00.0"
    hwmon = device(tmp_path, pci)
    device(tmp_path, other, "0x13c0")
    with pytest.raises(ValueError, match="Unexpected PCI"):
        r9700_clock_inputs([other], pci_root=tmp_path)
    with pytest.raises(ValueError, match="distinct"):
        r9700_clock_inputs([pci, pci], pci_root=tmp_path)
    (hwmon / "freq2_label").unlink()
    with pytest.raises(ValueError, match="Missing"):
        r9700_clock_inputs([pci], pci_root=tmp_path)


def test_excludes_partial_reads_and_post_wave_snapshots():
    rows = [{"begin_monotonic_s": a, "end_monotonic_s": b}
            for a,b in [(0.8, 1.1), (1.0, 1.1), (1.8, 2), (1.99, 2.01), (3, 3.1)]]
    assert decode_clock_samples(rows, 1, 2) == rows[1:3]
    assert decode_clock_samples(rows, 4, 5) == []
    with pytest.raises(ValueError, match="Reversed"):
        decode_clock_samples(rows, 5, 4)
