"""Bounded full-vocabulary KL scoring across native records and HF logits.
Use natural logs, renormalize both distributions, and reject token/score drift.
"""

import json, sys, hashlib
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer
from weights import ROOT

V = 202048


def panel(which):
    path = ROOT / "evaluation" / which
    t = Tokenizer.from_file(str(ROOT / "checkpoints/INT4/tokenizer.json"))
    triples = []
    y = []
    raw = []
    for line in (path / "kld.jsonl").read_text().splitlines():
        d = json.loads(line)
        ids = t.encode(d["prompt"], add_special_tokens=False).ids
        offset = d["score_from"]
        assert 0 <= offset < len(ids) - 1 and all(0 <= v < V for v in ids)
        triples.append(
            dict(source=d["source"], tokens=len(ids), score_from=offset, row0=len(y))
        )
        y.extend(ids[offset + 1 :])
        raw.extend(ids)
    assert (
        np.asarray(raw, dtype="<i4").tobytes() == (path / "expected.i32").read_bytes()
    )
    return triples, torch.tensor(y), raw


def read(path, docs, labels, ids):
    path = ROOT / path
    if path.is_dir():
        manifest = json.loads((path / "kld.json").read_text())
        assert (
            manifest["n_vocab"] == V
            and manifest["docs"] == docs
            and manifest["rows"] == len(labels)
        )
        assert (path / "tokens.i32").read_bytes() == np.asarray(
            ids, dtype="<i4"
        ).tobytes()
        buf = path / "logp.f16"
        assert buf.stat().st_size == len(labels) * V * 2
        return torch.from_numpy(
            np.memmap(buf, mode="c", dtype="<f2", shape=(len(labels), V))
        )
    y = torch.load(path, map_location="cpu", weights_only=True)
    assert y.shape == (len(labels), V)
    info = json.loads(
        (
            ROOT / "evaluation" / ("-".join(path.stem.split("-")[:2]) + ".json")
        ).read_text()
    )
    assert list(sum(info["ids"], [])) == ids and info["documents"] == [
        d["source"] for d in docs
    ]
    return y


def dist(p, q, t):
    p = p.double().log_softmax(-1)
    q = q.double().log_softmax(-1)
    d = (p.exp() * (p - q)).sum(-1)
    assert torch.isfinite(d).all() and d.min() > -1.0e-10
    i = p.argmax(1)
    j = q.argmax(1)
    z = p.topk(2, dim=1).values
    return torch.stack(
        [
            d,
            i == j,
            z[:, 0] - z[:, 1],
            p.gather(1, t[:, None]).flatten(),
            q.gather(1, t[:, None]).flatten(),
        ],
        1,
    )


def summary(z):
    k = z[:, 0]
    return dict(
        n=len(k),
        mean=k.mean().item(),
        p50=k.quantile(0.5).item(),
        p95=k.quantile(0.95).item(),
        p99=k.quantile(0.99).item(),
        max=k.max().item(),
        top1=z[:, 1].mean().item(),
        flips_margin_gt_1=int(((z[:, 1] == 0) & (z[:, 2] > 1)).sum()),
        ppl=(-z[:, 3:].mean(0)).exp().tolist(),
    )


def score(name, which, ref, candidate, control=False):
    docs, labels, ids = panel(which)
    x = read(ref, docs, labels, ids)
    y = read(candidate, docs, labels, ids)
    groups = {}
    for a, b, t in zip(x.split(24), y.split(24), labels.split(24), strict=True):
        groups.setdefault("full", []).append(dist(a, b, t))
        if control:
            reduced = b.double().log_softmax(-1).float().half()
            groups.setdefault("recording_only", []).append(dist(b, reduced, t))
            groups.setdefault("recorded_candidate", []).append(dist(a, reduced, t))
    report = dict(
        reference=ref,
        candidate=candidate,
        panel=which,
        vocab=V,
        token_sha=hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest(),
    )
    for mode, rows in groups.items():
        z = torch.cat(rows)
        by = {}
        for doc in docs:
            n = doc["tokens"] - 1 - doc["score_from"]
            by.setdefault(doc["source"].split("/")[0], []).append(
                z[doc["row0"] : doc["row0"] + n]
            )
        report[mode] = dict(
            summary=summary(z),
            categories={k: summary(torch.cat(b)) for k, b in by.items()},
        )
        np.save(ROOT / "evaluation" / f"{name}-{mode}.npy", z.numpy())
        print(mode, report[mode]["summary"], flush=True)
    (ROOT / "evaluation" / f"{name}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    score(*sys.argv[1:5], control="--floor" in sys.argv[5:])
