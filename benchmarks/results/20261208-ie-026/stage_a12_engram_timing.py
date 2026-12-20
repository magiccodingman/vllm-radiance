"""Time the existing Engram wait and row staging without introducing waits."""

import hashlib
from pathlib import Path
import sys


root, stock = map(Path, sys.argv[1:3])
expected = "425e445ad6cc92a57ae803e2e45ee3361d4c58e2b8c1772564aa614432e2bb74"
if hashlib.sha256(stock.read_bytes()).hexdigest() != expected:
    raise ValueError("Engram source differs from the inspected historical image")


def edit(path, before, after):
    content = path.read_text()
    if content.count(before) != 1:
        raise ValueError(f"unexpected host timing anchor in {path.name}")
    content = content.replace(before, after)
    compile(content, str(path), "exec")
    path.write_text(content)


timer = root / "iteration_timing.py"
edit(timer, "def mark_preparation(phase: str) -> None:",
     """def record_engram_host_timing(start: int, copied: int, ready: int, staged: int) -> None:
    timer = _active_timer.get()
    if timer is not None:
        timer.preparation_host_ns.update(engram_hash_and_copy=copied - start,
                                         engram_wait=ready - copied,
                                         engram_stage_rows=staged - ready)


def mark_preparation(phase: str) -> None:""")
edit(timer, '        if self.host_ns.keys() == {"offloader_sync", "graph_enqueue"}:',
     """        if "engram_wait" in self.preparation_host_ns:
            logger.info(
                "Radiance Engram host iteration(%d): hash_and_copy=%.4f ms, wait=%.4f ms, stage_rows=%.4f ms",
                self.index, *(self.preparation_host_ns[k] / 1e6 for k in
                              ("engram_hash_and_copy", "engram_wait", "engram_stage_rows")),
            )
        if self.host_ns.keys() == {"offloader_sync", "graph_enqueue"}:""")

engram = root / "ngram_embedding.py"
engram.write_bytes(stock.read_bytes())
edit(engram, """    num_tokens = input_ids.shape[0]
    for module, embedding in modules:
        ids = module.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
        embedding.copy_ids_to_host(ids)
    if input_ids.device.type != "cpu":
        with gpu_sync_allowed():
            torch.accelerator.current_stream().synchronize()
    for _, embedding in modules:
        embedding.stage_rows(num_tokens)""",
     """    from time import perf_counter_ns
    from vllm.v1.worker.iteration_timing import record_engram_host_timing

    started = perf_counter_ns()
    num_tokens = input_ids.shape[0]
    for module, embedding in modules:
        ids = module.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
        embedding.copy_ids_to_host(ids)
    copied = perf_counter_ns()
    if input_ids.device.type != "cpu":
        with gpu_sync_allowed():
            torch.accelerator.current_stream().synchronize()
    ready = perf_counter_ns()
    for _, embedding in modules:
        embedding.stage_rows(num_tokens)
    record_engram_host_timing(started, copied, ready, perf_counter_ns())""")

if sys.argv[3:4] in (["--queue"], ["--reader"], ["--reader-counters"]):
    edit(timer, "def record_engram_host_timing(start: int, copied: int, ready: int, staged: int) -> None:",
         """def sample_engram_queue() -> None:
    timer = _active_timer.get()
    if timer is None or timer._started is None:
        return
    events = (timer._previous_completion, timer._started[2], timer.preparation_events.get("embeddings"))
    for key, event in zip(("previous_end", "iteration_start", "before_model_inputs"), events, strict=True):
        if event is not None:
            timer.preparation_host_ns[f"engram_queue_{key}"] = int(event.query())


def record_engram_host_timing(start: int, copied: int, ready: int, staged: int) -> None:""")
    edit(timer, '        self._indices = count()',
         '        self._indices = count()\n        self._previous_completion = None')
    edit(timer, '        index, end = next(self._indices), _record_event()',
         '        index, end = next(self._indices), _record_event()\n        self._previous_completion = end')
    edit(timer, '        if "engram_wait" in self.preparation_host_ns:',
         """        if "engram_queue_previous_end" in self.preparation_host_ns:
            logger.info(
                "Radiance Engram queue iteration(%d): previous_end=%d iteration_start=%d before_model_inputs=%d",
                self.index, *(self.preparation_host_ns.get(f"engram_queue_{k}", -1) for k in
                              ("previous_end", "iteration_start", "before_model_inputs")),
            )
        if "engram_wait" in self.preparation_host_ns:""")
    edit(engram, '    from vllm.v1.worker.iteration_timing import record_engram_host_timing',
         '    from vllm.v1.worker.iteration_timing import record_engram_host_timing, sample_engram_queue')
    edit(engram, '    copied = perf_counter_ns()\n    if input_ids.device.type != "cpu":',
         '    sample_engram_queue()\n    copied = perf_counter_ns()\n    if input_ids.device.type != "cpu":')

if sys.argv[3:4] in (["--reader"], ["--reader-counters"]):
    edit(timer, "def sample_engram_queue() -> None:", """def record_engram_reader(elapsed: int, rows: int, size: int) -> None:
    timer = _active_timer.get()
    if timer is None:
        return
    data = timer.preparation_host_ns
    data["reader_ns"] = data.get("reader_ns", 0) + elapsed
    data["reader_max_ns"] = max(data.get("reader_max_ns", 0), elapsed)
    data["reader_calls"] = data.get("reader_calls", 0) + 1
    data["reader_rows"] = data.get("reader_rows", 0) + rows
    data["reader_bytes"] = data.get("reader_bytes", 0) + rows * size


def sample_engram_queue() -> None:""")
    edit(timer, '        if "engram_wait" in self.preparation_host_ns:',
         """        data = self.preparation_host_ns
        if "reader_calls" in data:
            logger.info(
                "Radiance Engram reader iteration(%d): calls=%d rows=%d logical_bytes=%d batch_total=%.4f ms max_batch=%.4f ms",
                self.index, data["reader_calls"], data["reader_rows"], data["reader_bytes"],
                data["reader_ns"] / 1e6, data["reader_max_ns"] / 1e6,
            )
        if "engram_wait" in self.preparation_host_ns:""")
    edit(engram, """                fs_io_C.batch_read_spans(
                    direct.numpy(), start.numpy(), row_bytes, rows.numpy()
                )""",
         """                from time import perf_counter_ns
                from vllm.v1.worker.iteration_timing import record_engram_reader

                arguments = direct.numpy(), start.numpy(), row_bytes, rows.numpy()
                begin = perf_counter_ns()
                fs_io_C.batch_read_spans(*arguments)
                record_engram_reader(perf_counter_ns() - begin, direct.numel(), row_bytes)""")

counter_probe = sys.argv[3:4] == ["--reader-counters"]
if counter_probe:
    device_stat = Path(sys.argv[4])
    if not device_stat.is_absolute() or device_stat.name != "stat" or not device_stat.is_file():
        raise ValueError("expected the checkpoint block device statistics file")
    edit(timer, "def record_engram_reader(elapsed: int, rows: int, size: int) -> None:",
         """def record_engram_reader_counters(values: tuple[int, ...]) -> None:
    timer = _active_timer.get()
    if timer is not None:
        keys = ("throttle_events", "throttle_us", "cpu_usage_us", "block_reads",
                "block_sectors", "block_read_ms", "caller_cpu_ns", "caller_runnable_ns")
        for key, value in zip(keys, values, strict=True):
            timer.preparation_host_ns[key] = timer.preparation_host_ns.get(key, 0) + value


def record_engram_reader(elapsed: int, rows: int, size: int) -> None:""")
    edit(timer, '        if "reader_calls" in data:',
         """        if "throttle_events" in data:
            keys = ("throttle_events", "throttle_us", "cpu_usage_us", "block_reads",
                    "block_sectors", "block_read_ms", "caller_cpu_ns", "caller_runnable_ns")
            logger.info("Radiance Engram counters iteration(%d): %s", self.index,
                        ",".join(str(data[key]) for key in keys))
        if "reader_calls" in data:""")
    edit(engram, "class Qwen4ExpPLEDiskOffloadEmbedding(", """_reader_counter_fds = None


def _sample_reader_counters():
    from time import thread_time_ns

    global _reader_counter_fds
    if _reader_counter_fds is None:
        _reader_counter_fds = tuple(os.open(path, os.O_RDONLY | os.O_CLOEXEC) for path in (
            "/sys/fs/cgroup/cpu.stat", "/a12-checkpoint-nvme-stat", "/proc/thread-self/schedstat"
        ))
    cpu_fd, disk_fd, sched_fd = _reader_counter_fds
    cpu = dict(line.split() for line in os.pread(cpu_fd, 4096, 0).splitlines())
    block = os.pread(disk_fd, 4096, 0).split()
    scheduler = os.pread(sched_fd, 4096, 0).split()
    return (int(cpu[b"nr_throttled"]), int(cpu[b"throttled_usec"]), int(cpu[b"usage_usec"]),
            int(block[0]), int(block[2]), int(block[3]), thread_time_ns(), int(scheduler[1]))


class Qwen4ExpPLEDiskOffloadEmbedding(""")
    edit(engram, "                from vllm.v1.worker.iteration_timing import record_engram_reader",
         "                from vllm.v1.worker.iteration_timing import record_engram_reader, record_engram_reader_counters")
    edit(engram, """                begin = perf_counter_ns()
                fs_io_C.batch_read_spans(*arguments)
                record_engram_reader(perf_counter_ns() - begin, direct.numel(), row_bytes)""",
         """                before = _sample_reader_counters()
                begin = perf_counter_ns()
                fs_io_C.batch_read_spans(*arguments)
                elapsed = perf_counter_ns() - begin
                after = _sample_reader_counters()
                record_engram_reader(elapsed, direct.numel(), row_bytes)
                record_engram_reader_counters(tuple(b - a for a, b in zip(before, after, strict=True)))""")

for lane in ("a1", "b1"):
    directory = root / lane
    compose = directory / "compose.yml"
    source = compose.read_text()
    anchor = "      - qwen4-cache:/cache\n"
    if source.count(anchor) != 1:
        raise ValueError("unexpected volume anchor in historical configuration")
    compose.write_text(source.replace(anchor, anchor +
        f"      - {engram}:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ngram_embedding.py:ro\n"))
    if counter_probe:
        render = compose.read_text()
        compose.write_text(render.replace(anchor, anchor + f"      - {device_stat}:/a12-checkpoint-nvme-stat:ro\n"))
    manifest = directory / "inputs.sha256"
    paths = [Path(line.split("  ", 1)[1]) for line in manifest.read_text().splitlines()] + [engram, stock]
    manifest.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in paths))
