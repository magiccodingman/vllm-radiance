"""Build related RAD2 recipes with provenance-bound native rad-convert reuse.

The operator supplies a private local cache and an immutable, complete runtime
directory (bin/rad-convert may be a pinned site launcher). One writer at a time.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def stamp(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


class Files:
    """Memoize by local file identity, including hard-linked Gram aliases."""

    def __init__(self, index, readers=2):
        self.readers = readers
        self.index = index

    def sha(self, path):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"expected a regular file: {path}")
        key = str(stamp(path))
        if key not in self.index:
            with path.open("rb") as stream:
                self.index[key] = hashlib.file_digest(stream, "sha256").hexdigest()
        if str(stamp(path)) != key:
            raise ValueError(f"input changed while reading {path}")
        return self.index[key]

    def tree(self, root):
        paths = {}
        unique = {}
        for path in sorted(root.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"symlink in input tree: {path}")
            if not path.is_dir():
                if not path.is_file():
                    raise ValueError(f"unsupported input: {path}")
                key = str(stamp(path))
                paths[path] = key
                if key not in self.index:
                    unique[key] = path
        if unique:
            with ThreadPoolExecutor(max_workers=self.readers) as pool:
                list(pool.map(self.sha, unique.values()))
        result = {}
        for path, key in paths.items():
            if key != str(stamp(path)):
                raise ValueError(f"changed input: {path}")
            result[str(path.relative_to(root))] = self.index[key]
        if not result:
            raise ValueError(f"empty input tree: {root}")
        return digest(result)


def publish(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f, sort_keys=True, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def build(opts):
    cache = opts.cache.resolve()
    roots = [
        p.resolve(strict=True) for p in (opts.source, opts.calibration, opts.runtime)
    ]
    if any(cache == r or cache in r.parents or r in cache.parents for r in roots):
        raise ValueError("use a separate cache")
    cache.mkdir(exist_ok=True, parents=True, mode=0o700)
    with (cache / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return locked(opts, cache, roots)


def locked(opts, cache, roots):
    source, calibration, runtime = roots
    index = cache / "local-files.json"
    files = Files(
        json.loads(index.read_text()) if index.exists() and not opts.rehash else {},
        opts.readers,
    )
    env = dict(
        os.environ,
        CALIB=str(calibration),
        RADIANCE_HOME=str(runtime / "share/radiance"),
    )
    controls = {
        k: env.get(k)
        for k in (
            "RAD_IQR_SHARED_GRAM",
            "RAD_LQ_LAPACK",
            "RADIANCE_LQ_TCQ_ISA",
            "RAD_IQR_LANES",
            "RAD_IQR_SPLIT",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "OPENBLAS_CORETYPE",
        )
    }
    args = ["--gpus", opts.gpus, "--large-f32-bytes", str(opts.threshold)]
    for item in opts.setting:
        args.extend(["--set", item])
    for glob in opts.defer:
        args.extend(["--defer", glob])
    identity = {
        "format": 2,
        "paths": [str(root) for root in roots],
        "source": files.tree(source),
        "calibration": files.tree(calibration),
        "runtime": files.tree(runtime),
        "controls": controls,
        "args": args,
    }
    folder = cache / digest(identity)
    folder.mkdir(exist_ok=True)
    manifest = folder / "identity.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("damaged identity")
    publish(manifest, identity)
    publish(index, files.index)
    donors = {}
    for receipt in sorted(folder.glob("*.receipt")):
        entry = json.loads(receipt.read_text())
        signature = entry.pop("receipt_digest")
        if digest(entry) != signature:
            raise ValueError("damaged receipt")
        name = receipt.stem
        path = folder / (name + ".rad")
        if (
            entry["identity"] != folder.name
            or digest(entry["recipe"]) != name
            or files.sha(path) != entry["sha256"]
            or Path(str(path) + ".journal").exists()
        ):
            raise ValueError(f"invalid donor: {path}")
        donors[name] = path
    if opts.index_only:
        publish(index, files.index)
        print(folder, len(donors), "verified donors", flush=True)
        return []
    outputs = []
    for recipe in opts.recipes:
        text = recipe.read_text()
        # No ambient substitutions, per-recipe calibration directories or
        # external codebooks. Only the calibrated MAD trellis subset is allowed.
        rules = 0
        for line in text.splitlines():
            parts = line.partition("#")[0].split()
            if not parts:
                continue
            rules += 1
            if (
                parts[1:2] != ["gptq"]
                or "tcq_code=mad" not in parts
                or [v for v in parts if v.startswith("calib=")] != ["calib=$CALIB"]
                or any(
                    "$" in v or "/" in v or "\\" in v
                    for v in parts
                    if v != "calib=$CALIB"
                )
            ):
                raise ValueError(f"unsupported rule: {line}")
            params = [piece.partition("=")[0] for piece in parts[2:]]
            allowed = {
                "codes",
                "tcq",
                "tcq_code",
                "tcq_rows",
                "block",
                "group",
                "scale",
                "dyn",
                "transform",
                "tcq_gain",
                "damp",
                "tcq_order",
                "calib",
            }
            if (
                len(set(params)) != len(params)
                or set(params) - allowed
                or not any(re.fullmatch(r"codes=u[2-7]", param) for param in parts)
            ):
                raise ValueError(f"unsupported parameters: {line}")
        if not rules:
            raise ValueError("empty recipe")
        key = digest(text)
        if key not in donors:
            start = time.monotonic()
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                rule = Path(tmp) / "recipe"
                rule.write_text(text)
                out = Path(tmp) / "model.rad"
                cmd = [
                    str(runtime / "bin/rad-convert"),
                    str(source),
                    *args,
                    "--recipe",
                    str(rule),
                ]
                for donor in donors.values():
                    cmd.extend(["--reuse", str(donor)])
                if opts.reuse_only:
                    if not donors:
                        raise ValueError("no verified donors for reuse-only build")
                    cmd.append("--reuse-only")
                subprocess.run([*cmd, "-o", str(out)], env=env, check=True)
                with out.open("rb") as f:
                    header = f.read(16)
                if (
                    Path(str(out) + ".journal").exists()
                    or out.stat().st_size < 248
                    or header[:8] != b"RAD1\x02\0\0\0"
                    or int.from_bytes(header[8:16], "little") != out.stat().st_size
                ):
                    raise ValueError("incomplete conversion")
                if [files.tree(r) for r in roots] != [
                    identity[k] for k in ("source", "calibration", "runtime")
                ]:
                    raise ValueError("conversion inputs changed")
                path = folder / (key + ".rad")
                os.replace(out, path)
                record = {
                    "identity": folder.name,
                    "recipe": text,
                    "sha256": files.sha(path),
                    "seconds": time.monotonic() - start,
                    "donors": list(donors),
                }
                publish(
                    path.with_suffix(".receipt"),
                    dict(record, receipt_digest=digest(record)),
                )
                donors[key] = path
        outputs.append(donors[key])
        print(recipe, donors[key], flush=True)
    publish(index, files.index)
    return outputs


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "calibration", "runtime", "cache"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--gpus", required=True)
    p.add_argument("--readers", type=int, choices=(1, 2, 3, 4), default=2)
    p.add_argument("--threshold", type=int, default=1048576)
    p.add_argument("--setting", action="append", default=[])
    p.add_argument("--defer", action="append", default=[])
    p.add_argument("--rehash", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--reuse-only", action="store_true")
    mode.add_argument(
        "--index-only",
        action="store_true",
        help="prime hashes and verify donors without launching the converter",
    )
    p.add_argument("recipes", type=Path, nargs="*")
    opts = p.parse_intermixed_args(argv)
    if opts.index_only == bool(opts.recipes):
        p.error("provide either recipes or --index-only")
    return opts


if __name__ == "__main__":
    build(parse())
