#!/usr/bin/env python3
"""Verify v0.35 private per-rank regions and preserve the replicated-layout guard."""
import sysconfig
from pathlib import Path
from _patchlib import apply
LIB = Path(sysconfig.get_paths()["purelib"])


def main():
    path = LIB / "vllm/v1/kv_offload/cpu/spec.py"
    # v0.35 allocates independent per-rank regions. Splitting each one
    # again would divide usable capacity by the tensor-parallel degree.
    source = path.read_text()
    for fragment in (
        'engine_id += f"_{self.config.parallel.rank}"',
        "self.cpu_page_size_per_worker, self.BLOCK_SIZE_ALIGNMENT",
        "private=not self.replicated_layout,",
        "rank=0,",
        "kv_bytes_per_chunk=row_bytes,",
    ):
        if fragment not in source:
            raise SystemExit(f"Private CPU KV region contract drift: {fragment}")
    anchor = "from typing_extensions import override\n"
    helper = "from radiance_kv_offload import get_rank_sharded_enabled"
    apply(path, anchor, anchor + helper + "\n", helper, "rank-major policy import")
    anchor = "        self.replicated_layout = config.replicated_layout and self._uses_shared_region()\n"
    apply(path, anchor, anchor + (
        "        if get_rank_sharded_enabled() and world_size > 1 and self.replicated_layout:\n"
        '            raise RuntimeError("RADIANCE_KV_OFFLOAD_RANK_SHARDED is incompatible with replicated CPU KV layout")\n'
    ), "RADIANCE_KV_OFFLOAD_RANK_SHARDED is incompatible", "rank-major replicated guard")


if __name__ == "__main__":
    main()
