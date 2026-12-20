"""Prepare an opt-in, no-sync weight-load timing overlay for the pinned image."""

import argparse
from hashlib import sha256
from pathlib import Path


EXPECTED_SOURCE = "3139ad5e6e5b0acdc0e0e789fe9a6198af7832d6f165cba6a160fc62f630e394"

HELPER = '''

def _radiance_load_snapshot():
    cpu = resource.getrusage(resource.RUSAGE_SELF)
    with open("/proc/self/io", encoding="ascii") as proc_io:
        read_bytes = next(int(line.split()[1]) for line in proc_io if line.startswith("read_bytes:"))
    return (time.monotonic_ns(), cpu.ru_utime + cpu.ru_stime, cpu.ru_minflt,
            cpu.ru_majflt, read_bytes)


def _radiance_log_load_phase(phase, start):
    end = _radiance_load_snapshot()
    logger.info(
        "Radiance startup phase=%s wall_s=%.6f cpu_s=%.6f minflt=%d majflt=%d process_read_bytes=%d",
        phase, (end[0] - start[0]) / 1e9, end[1] - start[1],
        end[2] - start[2], end[3] - start[3], end[4] - start[4],
    )
'''


def replace(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise ValueError(f"Unexpected startup profiling anchor: {anchor!r}")
    return source.replace(anchor, replacement)


def stage(raw):
    if sha256(raw).hexdigest() != EXPECTED_SOURCE:
        raise ValueError("Unexpected base model loader source")
    source = raw.decode()
    source = replace(source, "import gc\n", "import gc\nimport resource\n")
    logger = "logger = init_logger(__name__)\n"
    source = replace(source, logger, logger + HELPER)
    for phase, anchor in (
        ("materialize_and_copy", "                self.load_weights(model, model_config)\n"),
        ("post_load_transform", "                process_weights_after_loading(model, model_config, target_device)\n"),
    ):
        source = replace(source, anchor, (
            "                _radiance_phase_start = _radiance_load_snapshot()\n"
            + anchor +
            f'                _radiance_log_load_phase("{phase}", _radiance_phase_start)\n'
        ))
    anchor = "                gc.collect()\n                torch.accelerator.empty_cache()\n"
    return replace(source, anchor, (
        "                _radiance_phase_start = _radiance_load_snapshot()\n"
        + anchor +
        '                _radiance_log_load_phase("discard_loader_temporaries", _radiance_phase_start)\n'
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = stage(args.source.read_bytes())
    compile(source, str(args.output), "exec")
    with args.output.open("x") as out:
        out.write(source)


if __name__ == "__main__":
    main()
