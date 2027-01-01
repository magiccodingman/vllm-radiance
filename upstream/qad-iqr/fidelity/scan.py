"""Layer-streamed paired scoring with byte-neutral donor substitutions."""

import argparse
import hashlib
import json
import re
import time
from copy import copy
from pathlib import Path

import numpy as np
import torch
from floor import (
    MuseGlimmerTextConfig,
    MuseGlimmerTextModel,
    MuseGlimmerTextRotaryEmbedding,
    Source,
    project,
)
from hidden import batches, forward_layer
from score import dist, panel, summary

from candidate import Candidate
from device_bound import bound
from pricing.prices import BASE_SHA, overlay, selection
from pricing.tiers import PINS
from refit.fit import install


def refitted(base, name):
    recipe, group, strength = name.split("-", 2)
    path = Path("refit") / (recipe + ".npz")
    with np.load(path, allow_pickle=False) as data:
        assert len(data.files) == 313
        patch = {
            key: data[key]
            for key in data.files
            if key.startswith("__")
            or group == "all"
            or key.split(".")[2].startswith(group)
        }
    assert len(patch) > 1
    c = copy(base)
    c.data = np.memmap(c.path, dtype="u1", mode="c")
    install(c, patch, float(strength))
    c.sha = hashlib.sha256(path.read_bytes() + name.encode()).hexdigest()
    return c, {key: name for key in patch if not key.startswith("__")}


@torch.inference_mode()
def run(which, names, fast=False, diagnostic=None, tier=None, policy="block"):
    policies = {
        "protectq",
        "floor",
        "tail",
        "delayed",
        "joint",
        "relative",
        "guarded",
        "refined",
        "gradient",
        "robust",
        "microq",
        "microgate",
        "microother",
        "block",
    }
    grouped = policy == "group"
    if grouped and not (
        tier
        and which in ("screen", "confirm")
        and names[0] == "control"
        and 2 <= len(names) <= 5
        and set(names[1:]) <= policies
    ):
        raise ValueError("invalid development group")
    if not grouped and (policy not in policies or (not tier and policy != "block")):
        raise ValueError(policy)
    historic = which == "heldout"
    if tier:
        if (
            tier not in PINS
            or (not grouped and names != ["control", "trial"])
            or diagnostic
            or which not in ("screen", "confirm", "heldout", "fresh")
        ):
            raise ValueError("use paired tier inputs")
        root = "transfer" if policy == "block" else f"transfer-{policy}"
        if grouped:
            root += "-" + "-".join(names[1:])
        dest = Path("evaluation") / root / tier / which
        dest.mkdir(parents=True, exist_ok=False)
    elif historic:
        if (
            not diagnostic
            or not re.fullmatch(r"[a-z][a-z0-9_]+", diagnostic)
            or names[0] != "control"
            or len(names) != 2
            or names[1] not in ("priced_block", "k48", "ctx3")
        ):
            raise ValueError("use an isolated paired baseline and one candidate")
        dest = Path("evaluation/diagnostics") / diagnostic
        dest.mkdir(parents=True, exist_ok=False)
    elif diagnostic is not None:
        if (
            not re.fullmatch(r"[a-z][a-z0-9_]+", diagnostic)
            or names[:2] != ["control", "query"]
            or which not in ("screen", "confirm")
        ):
            raise ValueError("diagnostics require both controls on development data")
        dest = Path("evaluation/diagnostics") / diagnostic
        dest.mkdir(parents=True, exist_ok=False)
    if fast:
        from fast_decode import read

        if names[0] != "control" or (
            not tier
            and not historic
            and not Path(f"evaluation/{which}-control.json").exists()
        ):
            raise ValueError(
                "accelerated screening requires an existing control and control first"
            )
    bound()
    docs, labels, raw = panel(which)
    reference = Path(f"scratch/INT4-{which}-1024.hidden")
    if historic:
        reference = Path("/prior/scratch/INT4-heldout-1024.hidden")
        with reference.open("rb") as f:
            assert (
                hashlib.file_digest(f, "sha256").hexdigest()
                == "f257b898905786db8dea29e293771e866a17b2553c4483b2e003a8f3ba07d23b"
            )
    ref = torch.load(reference, map_location="cpu", weights_only=True)
    assert ref["docs"] == docs and ref["ids"] == raw
    assert ref["source"] == json.loads(Path("manifests/INT4.json").read_text())["sha"]
    src = Source("INT4")
    cfg = MuseGlimmerTextConfig.from_pretrained(src.path, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = MuseGlimmerTextModel(cfg).eval()
    rope = MuseGlimmerTextRotaryEmbedding(cfg, device="cuda")
    base = Candidate("INT4", Path("/old") / f"{tier or 'IQ3R'}-plus.rad")
    assert base.sha == (PINS[tier] if tier else BASE_SHA)
    candidates = {"control": base}
    swaps = {"control": {}}
    for name in names:
        if name == "blockfile" and not tier:
            path = Path("/models/priced_block.rad")
            c = Candidate("INT4", path)
            assert (
                c.sha
                == "3307f48b941c0ff41cd1f16ea423e3f408c52e5b1486d575dfcacc998a9bc9c0"
            )
            assert path.stat().st_size == base.path.stat().st_size
            candidates[name] = c
            # Read all matrices independently for this frozen comparison.
            swaps[name] = dict.fromkeys(c.plan, name)
        elif tier and (name == "trial" or (grouped and name in policies)):
            path = Path("/models") / f"{tier}-{name if grouped else policy}.rad"
            c = Candidate("INT4", path)
            assert path.stat().st_size == base.path.stat().st_size
            data = json.loads(path.with_suffix(".json").read_text())
            old = json.loads(base.path.with_suffix(".json").read_text())
            altered = {
                k for k, v in data["weights"].items() if old["weights"][k][1] != v[1]
            }
            if not altered or altered != set(data["changed"]):
                raise ValueError("transfer payload drift")
            candidates[name] = c
            swaps[name] = dict.fromkeys(altered, name)
        elif name == "ctx3":
            file = Path("/models/ctx3.rad")
            c = Candidate("INT4", file)
            data = json.loads(file.with_suffix(".json").read_text())
            plan = json.loads(Path("manifests/context3.json").read_text())
            assert plan["base"] == base.sha and data["changed"] == plan["used"]
            assert file.stat().st_size == base.path.stat().st_size
            for key, row in base.obj.items.items():
                assert c.obj.enc(c.obj.items[key]) == base.obj.enc(row)
            candidates[name] = c
            swaps[name] = dict.fromkeys(plan["used"], name)
        elif name == "blockctx":
            # Keep the block allocator's changes, substitute only the unchanged
            # three-bit sites for which we have a matched mixed-context donor.
            if "ctx3" not in candidates:
                raise ValueError("specify ctx3 before blockctx on development panels")
            block = candidates.get("priced_block") or overlay(base, "priced_block")
            ctx = candidates["ctx3"]
            selected = selection("priced_block")
            keys = swaps["ctx3"].keys() - selected.keys()
            if not keys:
                raise ValueError("empty context intersection")
            combined = copy(block)
            combined.reader_for = lambda k, a=ctx, b=block, ks=keys: (
                a if k in ks else b.reader_for(k)
            )
            combined.read = lambda k, c=combined: c.reader_for(k).read(k)
            combined.sha = (
                "virtual-"
                + hashlib.sha256(
                    json.dumps([block.sha, ctx.sha, sorted(keys)]).encode()
                ).hexdigest()
            )
            candidates[name] = combined
            swaps[name] = {**selected, **dict.fromkeys(keys, "ctx3")}
        elif name.startswith("norm_"):
            from norm_balance import modified

            candidates[name], swaps[name] = modified(base, name)
        elif name.startswith("codes_"):
            c = copy(base)
            c.data = np.memmap(c.path, dtype="u1", mode="c")
            path = Path("refit") / (name[6:] + ".npz")
            swaps[name] = {}
            with np.load(path, allow_pickle=False) as patch:
                assert str(patch["__sha256__"]) == BASE_SHA
                for key in patch.files:
                    if key == "__sha256__":
                        continue
                    assert re.fullmatch(r"blk\.[0-9]+\.attn_[kv]\.weight", key)
                    dst = c.arrays(key)[0]
                    value = patch[key]
                    assert dst.shape == value.shape and dst.dtype == value.dtype
                    dst[:] = value
                    swaps[name][key] = name
            assert swaps[name]
            c.sha = hashlib.sha256(path.read_bytes()).hexdigest()
            candidates[name] = c
        elif "-" in name:
            candidates[name], swaps[name] = refitted(base, name)
        elif name != "control":
            swaps[name] = selection(name)
            candidates[name] = overlay(base, name)
    groups = batches(docs, raw, "cuda")
    emb = base.vocab("token_embd.weight").cuda()
    first = [model.embed_tokens.embed_norm(emb[x]) for x, _ in groups]
    if historic:
        first = [x.cpu() for x in first]
    states = {name: list(first) for name in names}
    del emb, first
    for i, layer in enumerate(model.layers):
        start = time.monotonic()
        window = (
            cfg.sliding_window if cfg.layer_types[i] == "sliding_attention" else None
        )
        weights = {}
        for name, xs in states.items():
            params = {}
            for key, plan in base.plan.items():
                if not key.startswith(f"blk.{i}."):
                    continue
                stamp = (key, swaps[name].get(key))
                if stamp not in weights:
                    cand = candidates[name]
                    if fast and hasattr(cand, "reader_for"):
                        cand = cand.reader_for(key)
                    # Donor overlays override read() and must retain their own packing.
                    weights[stamp] = (
                        read(cand, key)
                        if fast and "read" not in vars(cand)
                        else cand.read(key).cuda()
                    )
                parts = plan["pieces"]
                for part, val in zip(
                    parts,
                    weights[stamp].split([p["shape"][0] for p in parts]),
                    strict=True,
                ):
                    params[part["tensor"].split(f"layers.{i}.")[1]] = val
            layer.load_state_dict(params, strict=True, assign=True)
            if historic and window is None:
                torch.cuda.empty_cache()
            for j, x in enumerate(xs):
                xs[j] = forward_layer(
                    layer, x.cuda(), cfg.layer_rope_theta[i], window, rope, 1024
                )
                if historic:
                    xs[j] = xs[j].cpu()
        layer.to_empty(device="meta")
        torch.cuda.synchronize()
        print(
            which,
            i,
            round(time.monotonic() - start, 2),
            torch.cuda.max_memory_allocated(),
            flush=True,
        )
    model.norm.load_state_dict(
        {"weight": base.read("output_norm.weight").cuda()}, assign=True
    )
    head = base.vocab("output.weight")
    for j in range(0, len(head), 4096):
        assert torch.equal(
            head[j : j + 4096], src.get("lm_head.weight", "cpu", slice(j, j + 4096))
        )
    head = head.cuda()
    for name, xs in states.items():
        rows = model.norm(
            torch.cat(
                [
                    x[start:]
                    for s, (_, starts) in zip(xs, groups, strict=True)
                    for x, start in zip(s, starts, strict=True)
                ]
            ).cuda()
        )
        assert rows.shape == ref["normalized"].shape and torch.isfinite(rows).all()
        losses = []
        for h, q, y in zip(
            ref["normalized"].split(192),
            rows.split(192),
            labels.split(192),
            strict=True,
        ):
            p = project(src, h.cuda(), "weights", head)
            r = project(src, q, "weights", head)
            losses.append(dist(p, r, y.cuda()).cpu())
        z = torch.cat(losses)
        metrics = summary(z)
        report = {
            "panel": which,
            "base": base.sha,
            "name": name,
            "identity": candidates[name].sha,
            "metrics": metrics,
            "fast": fast,
            "token_sha": hashlib.sha256(
                np.asarray(raw, dtype="<i4").tobytes()
            ).hexdigest(),
        }
        prefix = f"evaluation/{which}-{name}"
        if historic:
            from regression import compare

            historical = np.load(
                f"/v5/evaluation/{tier}-plus-heldout-0_to_1.npy"
                if tier
                else "/comparison/evaluation/INT4-IQ3R-1_to_2.npy"
            )
            assert np.array_equal(historical[:, 2:4], z.numpy()[:, 2:4])
            if name == "control":
                control = z.numpy()
                report["historical_exact"] = np.array_equal(historical, control)
            else:
                result = compare(control, z.numpy(), docs)
                (dest / "paired.json").write_text(json.dumps(result, indent=2))
                print(result, flush=True)
            report["diagnostic_only"] = True
            prefix = str(dest / (which + "-" + name))
        elif tier:
            prefix = str(dest / (which + "-" + name))
        elif diagnostic is not None:
            old_path = Path(prefix + ".json")
            if old_path.exists():
                old = json.loads(old_path.read_text())
                if any(old[k] != report[k] for k in ("token_sha", "identity", "base")):
                    raise ValueError("incompatible historical record")
                original = np.load(prefix + ".npy")
                if not np.array_equal(original[:, 2:4], z.numpy()[:, 2:4]):
                    raise ValueError("teacher drift")
                report["historical_exact"] = np.array_equal(original, z.numpy())
                print(name, "historical_exact", report["historical_exact"], flush=True)
            elif name in ("control", "query"):
                raise ValueError("missing control")
            report["diagnostic_only"] = True
            prefix = str(dest / (which + "-" + name))
        if Path(prefix + ".json").exists():
            old = json.loads(Path(prefix + ".json").read_text())
            if (
                old["token_sha"] != report["token_sha"]
                or old["identity"] != report["identity"]
            ):
                raise ValueError(f"identity drift on {name}")
            original = np.load(prefix + ".npy")
            if not np.array_equal(original, z.numpy()):
                delta = np.abs(original - z.numpy())
                raise ValueError(
                    (
                        name,
                        "score drift",
                        metrics,
                        (delta != 0).sum(axis=0),
                        delta.max(axis=0),
                    )
                )
            print("reproduced", name, flush=True)
            continue
        np.save(prefix + ".npy", z.numpy())
        Path(prefix + ".json").write_text(json.dumps(report, indent=2))
        print(name, metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "panel", choices=["development", "screen", "confirm", "fresh", "heldout"]
    )
    parser.add_argument("variants", nargs="+")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument(
        "--diagnostic",
        help="save a separate paired diagnostic replay, reporting historical drift",
    )
    parser.add_argument("--tier", choices=PINS)
    parser.add_argument("--policy", default="block")
    args = parser.parse_args()
    if len(set(args.variants)) != len(args.variants) or any(
        not re.fullmatch(r"[a-z][a-z0-9.+_-]*", v) for v in args.variants
    ):
        parser.error("supply distinct candidate names")
    run(args.panel, args.variants, args.fast, args.diagnostic, args.tier, args.policy)
