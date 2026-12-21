"""Fail closed on missing layers, unexpected planes, missing calibration, or overlapping native offsets."""

from pathlib import Path
import json, hashlib, re, sys, collections

root = Path(__file__).resolve().parents[1]


def verify(recipe, kind="INT4", phase="complete"):
    stem = f"{kind}-{recipe}"
    path = root / "candidates" / f"{stem}.rad"
    receipt = root / "manifests" / f"{stem}-{phase}.json"
    rec = json.loads(receipt.read_text())
    assert rec["bytes"] == path.stat().st_size
    assert not Path(str(path) + ".journal").exists()
    plan = {
        item["name"]: item
        for item in map(
            json.loads,
            (root / f"manifests/{recipe}-plan.jsonl").read_text().splitlines(),
        )
    }
    if rec.get("text_trunk_only"):
        plan = {
            k: v
            for k, v in plan.items()
            if k.startswith("blk.") or k == "output_norm.weight"
        }
        assert len(plan) == 573
    if phase == "pilot":
        plan = {k: v for k, v in plan.items() if k.startswith("blk.0.")}
    planes = collections.defaultdict(list)
    sizes = collections.Counter()
    ranges = []
    for row in (root / f"manifests/{stem}-{phase}.planes").read_text().splitlines():
        offset, size, key = row.split()
        offset, size = int(offset), int(size)
        assert (
            key in plan and size > 0 and offset >= 0 and offset + size <= rec["bytes"]
        ), row
        ranges.append((offset, offset + size, key))
        sizes[
            "vision"
            if key.startswith("v.")
            else "head"
            if key == "output.weight"
            else "embeddings"
            if key == "token_embd.weight"
            else "body"
        ] += size
        planes[key].append(size)
    assert set(planes) == set(plan)
    ranges.sort()
    for prev, present in zip(ranges, ranges[1:]):
        assert prev[1] <= present[0], (prev, present)
    calibrated = set()
    for key, p in plan.items():
        n, k = p["rows"], p["cols"]
        if p["stored"] == "as is":
            assert planes[key] == [n * k * 2], (key, planes[key], p)
        elif p["stored"].startswith("gptq "):
            b = int(re.search("codes=u([45])", p["stored"])[1])
            expected = (
                [n * k * b // 8, n * 4, 65536, 8, k // 128 * 4]
                if "scale.col=" in p["encoding"]
                else [n * k * b // 8, n * k // 128 * 2, 65536, 8]
            )
            assert planes[key] == expected, (key, planes[key], expected)
            calibrated.add((key[:-7], k))
        elif recipe == "iq8r":
            assert planes[key] == (
                [n * k, n * k // 128 * 2]
                if key == "output.weight"
                else [n * k, n * k // 256, n * 2]
            )
        else:
            raise ValueError(p)
    if calibrated:
        used = set()
        for suffix in (
            ("pilot", "complete")
            if phase == "complete" and "--in-place" in rec["argv"]
            else (phase,)
        ):
            log = (root / f"scratch/{stem}-{suffix}.log").read_text()
            assert not re.search(
                "no calibration|rounding it to nearest|not positive definite", log, re.I
            )
            for key, k in re.findall(
                r"GPTQ quantises '([^']+)' against 1 calibration file\(s\), K=(\d+)",
                log,
            ):
                used.add((key, int(k)))
        assert used == calibrated, (len(used), sorted(calibrated - used)[:4])
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    result = dict(
        sha256=sha,
        weight_count=len(planes),
        plane_count=len(ranges),
        calibrated=len(calibrated),
        payload_bytes=dict(sizes),
        overhead_bytes=rec["bytes"] - sum(sizes.values()),
        file_bytes=rec["bytes"],
        phase=phase,
    )
    print(result)
    (root / f"manifests/{stem}-{phase}-verified.json").write_text(
        json.dumps(result, indent=2)
    )


if __name__ == "__main__":
    verify(*sys.argv[1:])
