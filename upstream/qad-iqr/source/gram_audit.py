"""Fail closed on missing, mismatched, or misaddressed RADGRAM2 calibration inputs."""

from pathlib import Path
import json, struct, os, sys, hashlib

root = Path(__file__).resolve().parents[1]


def run(kind, partial=False):
    directory = root / "calibration" / f"{kind}-full"
    progress = json.loads(
        (directory / ("progress.json" if partial else "complete.json")).read_text()
    )
    corpus = json.loads((root / "manifests/corpus.json").read_text())["calib"]
    assert progress["input"] == corpus["ids"] and progress["source"] == kind
    n = len(progress["layers"])
    if not partial:
        assert n == 52
    sites = {}
    for recipe in ("screen4", "screen5"):
        names = set()
        for line in (root / f"manifests/{recipe}-plan.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["stored"] == "as is":
                continue
            assert "calib=/lab/calibration/" + kind + "-full" in row["stored"]
            assert row["name"].endswith(".weight")
            layer = int(row["name"].split(".")[1])
            if layer >= n:
                continue
            name = row["name"][:-7]
            file = directory / f"gram.r0.{name}.bin"
            with file.open("rb") as f:
                header = struct.unpack("<8sIIQII", f.read(32))
            assert header == (b"RADGRAM2", row["cols"], 0, corpus["tokens"], 0, 0), name
            st = file.stat()
            assert st.st_size == 32 + 4 * row["cols"] ** 2
            site = {
                "ffn_down": "mlp.down_proj",
                "ffn_gate_up": "mlp.gate_proj",
                "attn_output": "self_attn.o_proj",
            }.get(name.split(".")[-1], "self_attn.q_proj")
            key = (layer, site)
            assert sites.setdefault(key, st.st_ino) == st.st_ino
            assert progress["layers"][layer][site]["width"] == row["cols"]
            names.add(name)
        assert len(names) == n * 7
    assert len(set(sites.values())) == n * 4
    print(
        n,
        "layers",
        len(names),
        "projections",
        len(sites),
        "physical calibration matrices",
    )


if __name__ == "__main__":
    run(sys.argv[1], "--partial" in sys.argv)
