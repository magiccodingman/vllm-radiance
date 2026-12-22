"""Score several .hidden or native references in one bounded pass over a full native candidate."""

from hidden import panel, project, ROOT, Source, torch, json, sys, hashlib
from score import read, dist, summary
import numpy as np


def source_iter(path, docs, y, ids):
    if not path.endswith(".hidden"):
        a = read(path, docs, y, ids)
        if (ROOT / path).is_dir():
            # Validation above checked the manifest, token stream and exact extent.
            # Bound host pages registered by HIP to one reusable staging buffer.
            n, v = a.shape
            del a
            buf = np.empty((192, v), dtype="<f2")
            with (ROOT / path / "logp.f16").open("rb") as f:
                for start in range(0, n, 192):
                    batch = buf[: min(192, n - start)]
                    if f.readinto(batch) != batch.nbytes:
                        raise IOError("short native record")
                    yield torch.from_numpy(batch).cuda(non_blocking=False)
                assert f.read(1) == b""
        else:
            for part in a.split(192):
                yield part.cuda()
        return
    d = torch.load(ROOT / path, map_location="cpu", weights_only=True)
    assert d["docs"] == docs and d["ids"] == ids
    kind = d["kind"]
    assert (
        d["source"] == json.loads((ROOT / f"manifests/{kind}.json").read_text())["sha"]
    )
    src = Source(kind)
    head = torch.empty(
        src.config["vocab_size"],
        src.config["hidden_size"],
        device="cuda",
        dtype=torch.bfloat16,
    )
    for i in range(0, len(head), 8192):
        head[i : i + 8192] = src.get("lm_head.weight", "cuda", slice(i, i + 8192))
    assert d["normalized"].size(0) == len(y)
    for h in d["normalized"].split(192):
        yield project(src, h.cuda(), "weights", head)


@torch.inference_mode()
def run(name, which, paths):
    assert 2 <= len(paths) <= 4
    docs, y, ids = panel(which)
    sources = [source_iter(path, docs, y, ids) for path in paths]
    rows = {}
    for idx, parts in enumerate(zip(y.split(192), *sources, strict=True)):
        t = parts[0].cuda()
        for i in range(1, len(paths)):
            for j in range(i):
                z = dist(parts[j + 1], parts[i + 1], t)
                rows.setdefault(f"{j}->{i}", []).append(z.cpu())
        if idx % 20 == 0:
            print(idx, "batches", torch.cuda.max_memory_allocated(), flush=True)
    report = dict(
        paths=paths,
        panel=which,
        token_sha=hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest(),
        comparisons={},
    )
    for key, blocks in rows.items():
        z = torch.cat(blocks)
        by = {}
        for doc in docs:
            n = doc["tokens"] - 1 - doc["score_from"]
            by.setdefault(doc["source"].split("/")[0], []).append(
                z[doc["row0"] : doc["row0"] + n]
            )
        r = dict(
            overall=summary(z),
            categories={c: summary(torch.cat(b)) for c, b in by.items()},
        )
        report["comparisons"][key] = r
        print(key, r["overall"])
        np.save(
            ROOT / "evaluation" / f"{name}-{key.replace('->', '_to_')}.npy", z.numpy()
        )
    (ROOT / "evaluation" / f"{name}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[3:])
