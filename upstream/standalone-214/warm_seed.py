"""Opt-in, synthetic-only restart gate for warm_agents.py. See WARM.md."""

import asyncio
import hashlib
import json
import os
import re
import time
from pathlib import Path


def manifest(pin, inputs):
    if not re.fullmatch(r"[a-f0-9]{64}", pin):
        raise ValueError("set WARM_PIN to the private launch manifest SHA-256")
    return {
        "launch": pin,
        "prompts": [hashlib.sha256(json.dumps(p).encode()).hexdigest() for p in inputs],
    }


async def save(client, out, identity):
    live = Path(os.environ["WARM_NVME"]).resolve(strict=True)
    if live.stat().st_dev == Path("/").stat().st_dev or live.stat().st_mode & 0o077:
        raise ValueError("use a private benchmark mount off root")
    seed = live / "seed.kv"
    if seed.exists() or seed.is_symlink():
        raise FileExistsError(seed)
    start = time.monotonic()
    # The final reply can finish before host writeback drains. Keep this
    # outside timed waves. The actual restore gate remains authoritative.
    await asyncio.sleep(2)
    response = await client.post("/admin/prefix-cache/save", json={"model": "muse15"})
    response.raise_for_status()
    data = response.json()
    if not all(data[k] > 0 for k in ("bytes", "entries", "tokens", "snapshots")):
        raise ValueError("empty snapshot, do not reuse")
    state = live / "state.kv"
    if (
        data["path"] != "/benchcache/state.kv"
        or state.is_symlink()
        or not state.is_file()
    ):
        raise ValueError("unexpected snapshot path")
    state.rename(seed)
    result = {
        "identity": identity,
        "seconds": time.monotonic() - start,
        "cache": {k: data[k] for k in ("bytes", "entries", "tokens", "snapshots")},
    }
    with (out / "seed.json").open("x") as f:
        json.dump(result, f)


def resume(control: Path, identity, inputs, extend, size):
    if json.loads((control / "seed.json").read_text())["identity"] != identity:
        raise ValueError("incompatible launch or prompt fixture")
    next_inputs = []
    for i, p in enumerate(inputs):
        row = json.loads((control / f"{len(inputs)}-turn0.{i}.json").read_text())
        if len(row["tokens"]) != 32 or row["usage"]["prompt_tokens"] != len(p):
            raise ValueError("incomplete priming fixture")
        next_inputs.append(extend(p, row["tokens"], i, 0, size(i, 0)))
    return next_inputs


def verify(rows, expected):
    if len(rows) != len(expected) or not rows:
        raise ValueError("missing replay")
    for row, ref in zip(rows, expected, strict=True):
        if not row["match"] or row["input_sha"] != ref["input_sha"]:
            raise ValueError("replay changed input or output IDs")
        if not row["cached"] or row["cached"] != ref["cached"]:
            raise ValueError("replay missed or changed the cache boundary")
