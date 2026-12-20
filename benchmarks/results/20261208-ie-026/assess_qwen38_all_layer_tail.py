"""Align committed verifier rows with the separately marked target and both wire references."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from assess_qwen38_attention_trace import focal_value


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def committed(records, last):
    result = {}
    for i, step in enumerate(records):
        rows = step["rows"]
        positions = [r["position"] for r in rows]
        if positions != list(range(positions[0], positions[0] + len(rows))):
            raise ValueError("unexpected verifier packing")
        stop = (
            records[i + 1]["rows"][0]["position"] if i + 1 < len(records) else last + 1
        )
        if stop <= positions[0] or stop > positions[-1] + 1:
            raise ValueError("unbound commit boundary")
        for row in rows[: stop - positions[0]]:
            if row["position"] <= last:
                if row["position"] in result:
                    raise ValueError("duplicate committed position")
                result[row["position"]] = row
    return result



def compare_committed_rows(control, verifier, positions):
    """Compare fields at positions with an observed following scheduler boundary."""
    fields = ("token", "hidden_sha256", "logits_sha256", "top_ids", "top_scores")
    histories = []
    for records in (control, verifier):
        if len(records) < 2 or max(positions) >= records[-1]["rows"][0]["position"]:
            raise ValueError("missing observed commit boundary")
        histories.append(committed(records, records[-1]["rows"][-1]["position"]))
    left, right = histories
    if any(pos not in left or pos not in right for pos in positions):
        raise ValueError("missing committed comparison row")
    return {
        str(pos): {key: left[pos][key] == right[pos][key] for key in fields}
        for pos in positions
    }


def assess(root, target):
    mark = root / "capture/mtp"
    ref = target / "capture/control"
    marked_wire = json.loads((root / "mtp.private.json").read_bytes())
    target_receipt = json.loads((target / "control.json").read_bytes())
    target_wire = json.loads(
        (
            root.parent / "ie026-qwen38-mtp-localize-zTP02K03/control.private.json"
        ).read_bytes()
    )[target_receipt["fixture_digest"]]["initial"]
    marked_target = json.loads(
        (
            root.parent / "ie026-qwen38-attention-cxJpOVyR/control.private.json"
        ).read_bytes()
    )
    if (
        sha256(json.dumps(marked_target, separators=(",", ":")).encode()).hexdigest()
        != target_receipt["candidate_sha256"]
    ):
        raise ValueError("marked target wire failed archived digest")
    marked_vs_marked = {
        key: [
            i
            for i, (a, b) in enumerate(
                zip(marked_wire[key], marked_target[key], strict=True)
            )
            if a != b
        ]
        for key in ("ids", "chosen", "top")
    }
    result = []
    for rank in range(2):
        refs = read(ref / f"rank{rank}.jsonl")
        target_rows = {r["position"]: r for step in refs for r in step["rows"]}
        if set(target_rows) != set(range(13, 45)):
            raise ValueError("target retained positions changed")
        raw = read(mark / f"rank{rank}.jsonl")
        # The native recorder captures speculative rejected rows too; drop all rows
        # starting at the next step's first position. Retain only the common prefix.
        first_later = next(
            i for i, s in enumerate(raw) if s["rows"][0]["position"] > 44
        )
        seq = committed(raw[:first_later], 44)
        if seq.keys() != target_rows.keys() or any(
            seq[p]["token"] != target_rows[p]["token"] for p in seq
        ):
            raise ValueError("input history mismatch")
        if any(seq[p]["token"] != marked_wire["ids"][p - 14] for p in seq if p >= 14):
            raise ValueError("committed history differs from emitted model tokens")
        d = {
            key: [p for p in target_rows if seq[p][key] != target_rows[p][key]]
            for key in ("hidden_sha256", "logits_sha256", "top_ids", "top_scores")
        }
        common = {}

        def indexed(folder, kind):
            return {
                pos: (row, idx)
                for row in read(folder / f"{kind}-rank{rank}.jsonl")
                for idx, pos in enumerate(row["positions"])
            }

        a, b = indexed(mark, "layers"), indexed(ref, "layers")
        x, y = indexed(mark, "gdn0"), indexed(ref, "gdn0")
        for pos in sorted(a.keys() & b.keys()):
            aa, ai = a[pos]
            bb, bi = b[pos]
            xx, xi = x[pos]
            yy, yi = y[pos]
            if xx["step"] != aa["step"] or yy["step"] != bb["step"]:
                raise ValueError("GDN event step mismatch")
            common[pos] = {
                "unequal_decoder_layers": [
                    k
                    for k in range(64)
                    if focal_value(aa["layers"][str(k)], ai)
                    != focal_value(bb["layers"][str(k)], bi)
                ],
                "embedding_equal": aa["embedding"][ai] == bb["embedding"][bi],
                "gdn_equal": {
                    k: xx["rows"][k] == yy["rows"][k]
                    for k in sorted(xx["rows"].keys() & yy["rows"].keys())
                },
            }
        native = {
            str(k): v - max(seq[14]["top_scores"])
            for k, v in zip(seq[14]["top_ids"], seq[14]["top_scores"], strict=True)
        }
        wire = {}
        for name, arm in (
            ("marked_candidate", marked_wire),
            ("unmarked_target", target_wire),
        ):
            score = arm["top"][1]
            gaps = {
                k.removeprefix("token_id:"): v - max(score.values())
                for k, v in score.items()
            }
            if set(gaps) != set(native):
                raise ValueError(
                    "unexpected top-five membership at first changed score"
                )
            wire[name] = {k: gaps[k] - v for k, v in native.items()}
        result.append(
            dict(
                rank=rank,
                shared_positions=[13, 44],
                rank_local_mismatches=d,
                decoder_and_gdn=common,
                marked_pos14_vs_output_index1_score_gap_residuals=wire,
            )
        )
    return dict(
        run=root.name,
        target_capture=target.name,
        target_marked_wire=target_receipt,
        differing_output_indices_against_marked_target=marked_vs_marked,
        ranks=result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("target", type=Path)
    a = p.parse_args()
    print(json.dumps(assess(a.root, a.target), indent=2))
