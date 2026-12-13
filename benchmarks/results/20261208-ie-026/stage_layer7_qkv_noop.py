"""Stage the authenticated layer-seven QKV serving comparator without substitution."""

import argparse
import json
from pathlib import Path

from stage_layer5_staged_candidate import copy_sealed_inputs, digest
from stage_layer6_attention_hc import rewrite

GEOMETRIES = (2164, 2292)
OBSERVER = Path("ie026_qwen4_prefill_boundary.py")
HOOK = Path("hooks/qsa-layer3.py")


def stage(source, replay, target, *, layer=7):
    if (source.parent != replay.parent or target.parent != source.parent
            or any(target.iterdir()) or not target.name.startswith(f"ie026-a12-layer{layer}-qkv-noop-")):
        raise ValueError("QKV no-op requires fresh sibling scratch")
    for run in (source, replay):
        if (run / "exit-status.txt").read_text().strip() != "0" or not (run / "restored-stream.json").stat().st_size:
            raise ValueError("QKV prerequisite did not restore")
    proof = json.loads((source / "assessment.json").read_bytes())
    if (proof["run"] != source.name or proof["wires_exact"] != 6
            or [rank["rank"] for rank in proof["ranks"]] != [0, 1]
            or any(len(rank["waves"]) != 6 or any(w["first_difference"] != "raw-qkv"
                   for w in rank["waves"][4:]) for rank in proof["ranks"])):
        raise ValueError("layer-seven QKV is not the authenticated open boundary")
    screen = (replay / "results.jsons").read_text()
    decoder = json.JSONDecoder()
    inputs = copy_sealed_inputs(source, target)
    for rank in (0, 1):
        result, end = decoder.raw_decode(screen.lstrip())
        screen = screen.lstrip()[end:]
        if ((result["rank"], result["layer"], tuple(result["geometries"])) != (rank, layer, GEOMETRIES)
                or not result["native_stock_replayed"]
                or result["certified_screen"]["independently_checked_rows"] != 2164):
            raise ValueError("incomplete native and exact replay")
        history_path = source / "observations" / f"qsa-family-layer{layer}-rank-{rank}.jsonl"
        history = [json.loads(line) for line in history_path.read_text().splitlines()]
        for rows in GEOMETRIES:
            stem = f"layer{layer}-qkv-rank{rank}-m{rows}"
            metadata = json.loads((source / "observations" / f"{stem}.json").read_bytes())
            raw = [record["history"] for record in history if
                   (record["rows"], record["stage"]) == (rows, "raw-qkv")]
            if (metadata["weight_sha256"] != result["weight_sha256"]
                    or (metadata["rank"], metadata["rows"], metadata["focal_start"]) != (rank, rows, rows - 2164)
                    or not raw or any(panel != raw[0] for panel in raw)
                    or len(raw[0]) != 34 or raw[0][0]["sha256"] != metadata["output"]["sha256"]):
                raise ValueError("stock QKV geometry or source history changed")
            path = Path(f"observations/layer{layer}-qkv-plan-rank{rank}-m{rows}.json")
            (target / path).parent.mkdir(exist_ok=True)
            (target / path).write_text(json.dumps({
                "rank": rank, "rows": rows, "focal_start": rows - 2164,
                "weight_sha256": metadata["weight_sha256"],
                "operand_sha256": metadata["operand"]["sha256"], "stock_history": raw[0],
                "canonical_sha256": result["certified_screen"]["focal_sha256"],
            }) + "\n")
            inputs.append(path)
    if screen.strip() or not {OBSERVER, HOOK} <= set(inputs):
        raise ValueError("unexpected replay or overlay inputs")
    if layer == 11:
        rewrite(target / OBSERVER, "06a5caed8cced728b538b05501193036b875d28533b61f15cb67d43bdfaffde0", (
            ('"qsa-layer7-packed-trial-enabled" if layer == 7',
             'f"qsa-layer{layer}-packed-trial-enabled" if layer in (7, 11)'),
            ("    if layer == 7:\n        if torch.distributed.get_world_size() != 2:",
             '''    if layer == 11:
        if torch.distributed.get_world_size() != 2:
            raise ValueError("layer-eleven QKV requires TP2")
        before = mix_digest(output)
        output[start:start + 2164].copy_(output[start:start + 2164].clone())
        after = mix_digest(output)
        if before != after:
            raise ValueError("layer-eleven QKV no-op changed stock output")
        with (root / f"layer11-qkv-noop-rank{rank}.jsonl").open("a") as stream:
            print(json.dumps({"rank": rank, "rows": rows, "start": start, "before": before,
                              "after": after, "canonical_sha256": plan["canonical_sha256"]}), file=stream)
        return
    if layer == 7:
        if torch.distributed.get_world_size() != 2:'''),
        ))
        rewrite(target / HOOK, "47ef897deb575274f4777ed7e2dec5e8ed7db5c0556e9e20af4440807027a139", (
            ('''        if ".layers.11." in self.layer_name:
            from ie026_qwen4_prefill_boundary import retain_layer3_qsa_replay
            retain_layer3_qsa_replay(hidden_states, qkv, self.qkv_proj.weight, positions, layer=11)''',
             '''        if ".layers.11." in self.layer_name:
            from ie026_qwen4_prefill_boundary import intervene_layer3_qkv
            intervene_layer3_qkv(hidden_states, qkv, self.qkv_proj.weight, positions, layer=11)'''),
        ))
    else:
        rewrite(target / OBSERVER, "1b134b5a7c1d719e4ca9dec16d3f8887b579f0f6cd40531c2d515728030641a3", (
            ("def intervene_layer3_qkv(operand, output, weight, positions):",
             "def intervene_layer3_qkv(operand, output, weight, positions, *, layer=3):"),
            ('(root / "qsa-layer3-packed-intervene-enabled")',
             '(root / ("qsa-layer7-packed-trial-enabled" if layer == 7 else "qsa-layer3-packed-intervene-enabled"))'),
            ('f"layer3-qkv-plan-rank{rank}-m{rows}.json"', 'f"layer{layer}-qkv-plan-rank{rank}-m{rows}.json"'),
            ('    peer_sha256 = mix_digest(output[:start]) if start else None\n'
             '    output[start:start + 2164].copy_(focal)\n',
             '''    peer_sha256 = mix_digest(output[:start]) if start else None
    if layer == 7:
        if torch.distributed.get_world_size() != 2:
            raise ValueError("layer-seven QKV requires the sealed TP2 runtime")
        before = mix_digest(output)
        output[start:start + 2164].copy_(output[start:start + 2164].clone())
        after = mix_digest(output)
        if before != after:
            raise ValueError("layer-seven QKV no-op changed the packed output")
        with (root / f"layer7-qkv-noop-rank{rank}.jsonl").open("a") as stream:
            print(json.dumps({"rank": rank, "rows": rows, "start": start, "before": before,
                              "after": after, "canonical_sha256": plan["canonical_sha256"]}), file=stream)
        return
    output[start:start + 2164].copy_(focal)
'''),
        ))
        rewrite(target / HOOK, "3c562d27edd7438e4bea037b7f1fa90f4ea419904a9d0f37a391ad39144ac649", (
            ('''        if ".layers.7." in self.layer_name:
            from ie026_qwen4_prefill_boundary import retain_layer3_qsa_replay
            retain_layer3_qsa_replay(hidden_states, qkv, self.qkv_proj.weight, positions, layer=7)''',
             '''        if ".layers.7." in self.layer_name:
            from ie026_qwen4_prefill_boundary import intervene_layer3_qkv
            intervene_layer3_qkv(hidden_states, qkv, self.qkv_proj.weight, positions, layer=7)'''),
        ))
    for name in ("run.sh", "target/compose.yml"):
        path = target / name
        code = path.read_text()
        if code.count(source.name + "-target") != 1:
            raise ValueError("unexpected QKV runner identity")
        code = code.replace(source.name + "-target", target.name + "-target")
        if name.endswith(".yml"):
            if code.count(str(source) + "/observations:/radiance-observer") != 1:
                raise ValueError("unexpected QKV observation mount")
            code = code.replace(str(source) + "/", str(target) + "/")
        else:
            marker = f"qsa-layer{layer}-packed-replay-enabled"
            if code.count(marker) != 1:
                raise ValueError("unexpected QKV observation activation")
            code = code.replace(marker, f"qsa-layer{layer}-packed-trial-enabled")
        path.write_text(code)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "replay", "target"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layer", type=int, choices=(7, 11), default=7)
    args = parser.parse_args()
    stage(*(path.resolve(strict=True) for path in (args.source, args.replay, args.target)), layer=args.layer)
