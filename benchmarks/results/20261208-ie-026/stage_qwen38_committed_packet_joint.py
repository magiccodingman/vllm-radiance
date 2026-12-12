"""Select one existing guarded joint implementation for four authenticated serial steps."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
import torch
from assess_qwen38_committed_packet_capture import grade, load_graded, PACKET
from assess_qwen38_position16_family_capture import digest, GDN
from assess_qwen38_packet_rollover import MANIFEST, check, checksum
from stage_qwen38_pos15_raw import once


def build_contract(root, results, reference=None, capture_manifest=None, start=17):
    capture = grade(root, reference, capture_manifest, start)
    cells, packet, accepted = (capture[key] for key in ("cells", "packet", "accepted"))
    rows = {(x["position"], x["layer"], x["rank"]): x for x in results}
    expected = {(p, l, r) for p in packet for l in GDN for r in (0, 1)}
    check(
        len(results) == len(rows) and set(rows) == expected,
        "need 384 unique native rows",
    )
    out = {p: {} for p in packet}
    for cell in cells:
        raw = load_graded(root, cell, start)
        v, l, r = raw["values"], raw["layer"], raw["rank"]
        window = torch.cat((v["history"], v["mixed"].T), dim=1)
        for i, p in enumerate(packet):
            x = rows[p, l, r]
            y = digest(torch.cat([v[k][i].flatten() for k in ("q", "k", "v")]))
            conv = dict(
                current=digest(v["mixed"][i]),
                history=digest(window[:, i : i + 3]),
                weight=digest(v["weight"]),
                verifier_output=y,
                serial_next=digest(window[:, i + 1 : i + 4]),
            )
            rec = dict(
                entry_state=digest(v["packet_entry"]) if i == 0 else raw["post"][i - 1],
                next_state=raw["post"][i],
                output=digest(v["native_output"][i]),
            )
            check(
                all(x[k] == h for k, h in conv.items())
                and x["compact_output"] == y
                and x["accepted"] == accepted
                and [x["recurrence_" + k] for k in ("entry", "next", "output")]
                == list(rec.values()),
                "independent raw vs native replay",
            )
            n = x["stock_differing_words"]
            check(
                type(n) is int
                and 0 <= n <= 5120
                and (n == 0) == (x["stock_output"] == y)
                and len(bytes.fromhex(x["stock_output"])) == 32,
                "stock mismatch",
            )
            conv.update(
                stock_output=x["stock_output"], strides=[1048576, 1, 5120], bias=None
            )
            rec.update(
                a=digest(v["a"][i]),
                b=digest(v["b"][i]),
                A_log=digest(v["A_log"].float()),
                dt_bias=digest(v["dt_bias"].float()),
            )
            out[p].setdefault(str(l), {})[r] = dict(conv=conv, rec=rec)
    return out


def stage(root, refs):
    base = root.parent / "ie026-q38-packet1720-target-Kp7s3WmL"
    mf = base / "target/inputs.sha256"
    check(not root.exists() and checksum(mf) == MANIFEST["control"], "wrong baseline")
    subprocess.run(["sha256sum", "--check", "--quiet", mf], check=True)
    root.mkdir(mode=0o700)
    for d in ("target", "gate"):
        shutil.copytree(
            base / d, root / d, ignore=shutil.ignore_patterns("__pycache__")
        )
    for n in ("stream.py", "run.sh"):
        shutil.copy2(base / n, root / n)
    (root / "capture/control").mkdir(parents=True, mode=0o700)
    b = root / "target/ie026_gdn_boundary.py"
    m = root / "target/qwen_gdn_linear_attn.py"
    src = m.read_text()
    src = once(
        src,
        "        side16=SIDE16.get()",
        """        from ie026_gdn_boundary import ROLL, BAND_REFS
        side16=SIDE16.get()
        band=ROLL.get()
        bp=None
        if band is not None and band["role"]=="control" and len(band["packet"])==1 and band["packet"][0] in BAND_REFS:
            bp=band["packet"][0]
            if side16 is not None or band["indices"]!=[0]: raise ValueError("serial frame collision")
            side16=band""",
    )
    src = once(
        src,
        'if (side16["role"],side16["position"],side16["width"],side16["index"])!=("control",16,1,0) or frame is not None:',
        'if (bp is None and (side16["role"],side16["position"],side16["width"],side16["index"])!=("control",16,1,0)) or frame is not None:',
    )
    src = once(
        src,
        "segment_ref=P16_REFS[str(layer)][sr] if side16",
        "segment_ref=(P16_REFS if bp is None else BAND_REFS[bp])[str(layer)][sr] if side16",
    )
    # A rejected operand on either rank ends this diagnostic before any subsequent step.
    anchor = "            if blocked is not None: admitted=False"
    src = once(
        src,
        anchor,
        anchor
        + """
            if bp is not None and not admitted:
                from ie026_gdn_boundary import log_band_rejection

                log_band_rejection(band, layer, mismatch)
                raise ValueError(f"band operand rejection at {bp=} {layer=} {sr=} {mismatch=}")
""".rstrip(),
    )
    pre = '        path = folder / f"rollover-rank{rank}.jsonl"'
    entry = "    token = ROLL.set(f)"
    boundary_source = b.read_text()
    if max(refs) > 20:
        boundary_source = once(
            boundary_source, "ROLL_WINDOW = (17, 20)", f"ROLL_WINDOW = (17, {max(refs)})"
        )
    boundary = once(
        boundary_source,
        entry,
        """    if role == "control" and packet[0] in BAND_REFS:
        receipt = folder / f"correction-band-rank{rank}.jsonl"
        from hashlib import sha256

        request = next(iter(scheduler.num_scheduled_tokens))
        f["band_request"] = sha256(request.encode()).hexdigest()
        rows = [json.loads(line) for line in receipt.read_text().splitlines()] if receipt.exists() else []
        observed = [row["position"] for row in rows if row["request"] == f["band_request"]]
        expected = sorted(p for p in BAND_REFS if p < packet[0])
        if observed != expected:
            raise ValueError(f"band receipt order: rank={rank} position={packet[0]} {observed=} {expected=}")
""" + entry,
    )
    bound = (
        once(
            boundary,
            pre,
            """        if role=="control" and packet[0] in BAND_REFS:
            if packet!=[packet[0]]: raise ValueError("not serial")
            obs=f.pop("_verified16")
            if set(obs["segment_admission"])!=set(BAND_REFS[packet[0]]):raise ValueError("incomplete band")
            with os.fdopen(os.open(folder/f"correction-band-rank{rank}.jsonl",os.O_APPEND|os.O_WRONLY|os.O_CREAT,0o600),"a") as sink:
                print(json.dumps(dict(rank=rank,position=packet[0],request=f.pop("band_request"),states=obs)),file=sink)
"""
            + pre,
        )
        + """

def log_band_rejection(frame, layer, mismatch):
    folder = Path("/ie026-capture")
    path = folder / f"rejected-band-rank{frame['rank']}.json"
    completed = frame["layers"]
    payload = dict(
        rank=frame["rank"], position=frame["packet"][0],
        request=frame["band_request"], layer=layer, mismatch=mismatch,
        completed_layers=completed,
    )
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as sink:
        json.dump(payload, sink)
"""
        + "\nBAND_REFS="
        + repr(refs)
        + "\n"
    )
    paths = [Path(s.split("  ", 1)[1]) for s in mf.read_text().splitlines()]
    paths = [root / p.relative_to(base) if p.is_relative_to(base) else p for p in paths]
    check({m, b}.issubset(paths), "sealed changed files")
    for file, value in ((m, src), (b, bound)):
        compile(value, str(file), "exec")
        file.write_text(value)
    out = root / "target/inputs.sha256"
    out.write_text("".join(f"{checksum(p)}  {p}\n" for p in paths))
    subprocess.run(["sha256sum", "--check", "--quiet", out], check=True)
    return checksum(out)


def add_successor_contract(refs, capture, native, manifest, reference, successor_reference=None):
    successor = (capture, native, manifest)
    check(all(item is None for item in successor) or all(item is not None for item in successor),
          "successor requires capture, native evidence and manifest")
    check(capture is not None or successor_reference is None, "successor reference requires a successor capture")
    if capture is not None:
        reference = successor_reference if successor_reference is not None else reference
        check(reference is not None, "successor requires the composed verifier reference")
        refs.update(build_contract(capture, json.loads(native.read_bytes()), reference, manifest, 21))
    return refs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fresh", "verifier", "native"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--capture-manifest")
    parser.add_argument("--successor-capture", type=Path)
    parser.add_argument("--successor-native", type=Path)
    parser.add_argument("--successor-manifest")
    parser.add_argument("--successor-reference", type=Path)
    a = parser.parse_args()
    refs = build_contract(a.verifier, json.loads(a.native.read_bytes()), a.reference, a.capture_manifest)
    refs = add_successor_contract(
        refs, a.successor_capture, a.successor_native, a.successor_manifest, a.reference, a.successor_reference
    )
    print(stage(a.fresh.resolve(), refs))
