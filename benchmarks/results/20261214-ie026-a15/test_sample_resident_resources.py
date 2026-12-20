"""Check that telemetry is monotonic, PCI-scoped and unit-preserving."""

from pathlib import Path
import tempfile
import unittest

from sample_resident_resources import GPU_PCI, sample


class ResourceSampleTest(unittest.TestCase):
    def test_reads_both_pinned_devices_and_excludes_other_counters(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            proc, pci = root / "proc", root / "pci"
            (proc / "pressure").mkdir(parents=True)
            for name in ("memory", "io"):
                (proc / "pressure" / name).write_text("full avg10=1.00 total=100\n")
            (proc / "meminfo").write_text("MemAvailable: 7000 kB\nSwapFree: 5000 kB\n")
            (proc / "stat").write_text("cpu 1 2 3 4 5 6 7 8 9 10\n")
            (proc / "diskstats").write_text("259 0 nvme0n1 123 0 456\n8 0 sda 2 0 7\n")
            for number, address in enumerate(GPU_PCI, start=1):
                device = pci / address
                device.mkdir(parents=True)
                (device / "vendor").write_text("0x1002\n")
                for name, value in (("vram_used", 100 * number), ("vram_total", 3200), ("gtt_used", 42)):
                    (device / f"mem_info_{name}").write_text(str(value))
            first, second = sample(proc, pci), sample(proc, pci)
            self.assertLess(first["monotonic_ns"], second["monotonic_ns"])
            self.assertEqual(second["gpu_bytes"][GPU_PCI[1]]["vram_used"], 200)
            self.assertEqual(second["meminfo_kib"]["MemAvailable"], 7000)
            self.assertEqual(second["disk_counters"], {"nvme0n1": [123, 0, 456]})
            (pci / GPU_PCI[1] / "vendor").write_text("0xffff\n")
            with self.assertRaisesRegex(ValueError, "expected AMD device"):
                sample(proc, pci)


if __name__ == "__main__":
    unittest.main()
