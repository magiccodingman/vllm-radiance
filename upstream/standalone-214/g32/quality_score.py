"""CPU comparison for dense Muse radiance-kld-1 caches on identical forced histories."""

import argparse
import hashlib
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from quality_inputs import TOKENIZER, Tokenizer, split


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def corpus(path):
    tok = Tokenizer.from_file(str(TOKENIZER))
    fnv = 14695981039346656037
    docs, tokens, answer, sources, targets = [], [], [], [], []
    for line in path.read_bytes().splitlines():
        for byte in line:
            fnv = ((fnv ^ byte) * 1099511628211) & ((1 << 64) - 1)
        case = json.loads(line)
        source = case["source"]
        ids, boundary = split(tok, case["prompt"])
        n = case["score_tail"]
        if not 0 < n < len(ids) or source in sources:
            raise ValueError(f"Invalid tail size or duplicate source: {source}")
        docs.append(
            {
                "source": source,
                "tokens": len(ids),
                "row0": len(answer),
                "score_from": len(ids) - 1 - n,
            }
        )
        tokens.extend(ids)
        answer.extend(i >= boundary for i in range(len(ids) - n, len(ids)))
        targets.extend(ids[-n:])
        sources.extend([source] * n)
    return (
        {"docs": docs, "rows": len(answer), "corpus_fnv1a64": f"{fnv:016x}"},
        np.array(tokens, dtype="<i4"),
        np.array(answer),
        np.array(sources),
        np.array(targets),
    )


class Cache:
    def __init__(self, root, expected, tokens):
        self.hashes = {
            f: digest(root / f)
            for f in ("kld.json", "tokens.i32", "rows.f32", "top.bin", "logp.f16")
        }
        meta = json.loads((root / "kld.json").read_text())
        if (
            any(meta[k] != v for k, v in expected.items())
            or (root / "tokens.i32").read_bytes() != tokens.tobytes()
        ):
            raise ValueError(f"{root}: corpus/token mismatch")
        self.identity = {k: meta[k] for k in ("model", "n_vocab", "top", "format")}
        r, v, k = meta["rows"], meta["n_vocab"], meta["top"]
        if (
            meta["format"] != "radiance-kld-1"
            or not 0 < k <= v
            or tokens.min() < 0
            or tokens.max() >= v
        ):
            raise ValueError(f"{root}: invalid cache metadata")

        def array(name, dtype, shape):
            path = root / name
            if path.stat().st_size != np.prod(shape) * np.dtype(dtype).itemsize:
                raise ValueError(f"{path}: wrong byte count")
            return np.memmap(path, dtype=dtype, mode="r", shape=shape)

        self.logp = array("logp.f16", "<f2", (r, v))
        self.top = array("top.bin", [("id", "<i4"), ("lp", "<f4")], (r, k))
        self.nll = array("rows.f32", "<f4", (r, 2))[:, 0].astype(float)
        ids = self.top["id"]
        if (
            ids.min() < 0
            or ids.max() >= v
            or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
            or not np.isfinite(self.top["lp"]).all()
            or not np.isfinite(self.nll).all()
        ):
            raise ValueError(f"{root}: invalid top entries or NLL")

    def read(self, sl, targets):
        x = self.logp[sl].astype(float)
        np.put_along_axis(x, self.top[sl]["id"], self.top[sl]["lp"], axis=1)
        # Check native FP32 NLL against the actual next token before normalization.
        if not np.allclose(
            -x[np.arange(len(x)), targets[sl]], self.nll[sl], rtol=0.00051, atol=1e-6
        ):
            raise ValueError("Recorded NLL disagrees with next token")
        x -= np.log(np.exp(x).sum(axis=1, keepdims=True))
        return x


def compare(caches, targets, workers):
    pairs = list(itertools.permutations(caches, 2))
    kl = {p: np.empty(len(targets)) for p in pairs}
    top = {a: np.empty(len(targets), dtype=int) for a in caches}

    # Each job owns disjoint output rows. Keep the reduction order identical.
    def block(start):
        sl = slice(start, start + 8)
        logits = {a: c.read(sl, targets) for a, c in caches.items()}
        for a, p in logits.items():
            top[a][sl] = p.argmax(axis=1)
            prob = np.exp(p)
            for b, q in logits.items():
                if a == b:
                    continue
                with np.errstate(invalid="ignore"):
                    d = np.sum(prob * np.where(np.isfinite(p), p - q, 0.0), axis=1)
                if not np.isfinite(d).all() or d.min() < -1e-10:
                    raise ValueError(f"Invalid directional KL {a} -> {b}")
                kl[a, b][sl] = d

    starts = range(0, len(targets), 8)
    if workers == 1:
        for start in starts:
            block(start)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(block, starts))
    return top, kl


def score(path, roots, workers=1):
    meta, tokens, answer, sources, targets = corpus(path)
    caches = {p.name: Cache(p, meta, tokens) for p in roots}
    first = next(iter(caches.values()))
    if len(caches) != len(roots) or any(
        c.identity != first.identity for c in caches.values()
    ):
        raise ValueError(
            "Require unique cache names and matched model, format, vocab and top count"
        )
    top, kl = compare(caches, targets, workers)

    def summary(mask):
        arms = {}
        pairs = []
        for a, c in caches.items():
            arms[a] = {
                "nll": c.nll[mask].mean(),
                "top1_correct": int((top[a][mask] == targets[mask]).sum()),
            }
        for (a, b), d in kl.items():
            delta = (caches[b].nll - caches[a].nll)[mask]
            pairs.append(
                {
                    "ref": a,
                    "test": b,
                    "mean_kl": d[mask].mean(),
                    "p99_kl": np.quantile(d[mask], 0.99),
                    "max_kl": d[mask].max(),
                    "top1_matches": int((top[a][mask] == top[b][mask]).sum()),
                    "delta_nll": delta.mean(),
                    "lower_nll": int((delta < 0).sum()),
                    "higher_nll": int((delta > 0).sum()),
                }
            )
        return {"rows": int(mask.sum()), "arms": arms, "pairs": pairs}

    groups = {}
    for label, mask in [("answer", answer), ("pre_answer", ~answer)]:
        if not mask.any():
            continue
        groups[label] = {
            "total": summary(mask),
            "by_source": {
                s: summary(mask & (sources == s)) for s in np.unique(sources[mask])
            },
        }
    return dict(
        **meta,
        **first.identity,
        corpus_sha256=digest(path),
        tokenizer_sha256=digest(TOKENIZER),
        cache_sha256={a: c.hashes for a, c in caches.items()},
        groups=groups,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--manifest", type=Path, help="Require a frozen corpus and tokenizer SHA-256"
    )
    ap.add_argument("corpus", type=Path)
    ap.add_argument("caches", type=Path, nargs="+")
    ap.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = ap.parse_args()
    if len(args.caches) < 2:
        ap.error("Supply at least two recordings")
    if args.manifest:
        frozen = json.loads(args.manifest.read_text())
        if digest(TOKENIZER) != frozen["tokenizer_sha256"] or not any(
            part["file"] == args.corpus.name and part["sha256"] == digest(args.corpus)
            for part in frozen["splits"].values()
        ):
            ap.error("Corpus or tokenizer differs from the manifest")
    print(
        json.dumps(
            score(args.corpus, args.caches, args.workers), indent=2, allow_nan=False
        )
    )
