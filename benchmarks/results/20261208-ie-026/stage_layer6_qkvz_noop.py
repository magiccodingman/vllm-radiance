"""Stage the sealed layer-six focal QKVZ comparator in serving no-op mode."""

import argparse
import json
from pathlib import Path

from seal_gdn_qkvz_reference import seal
from stage_layer5_staged_candidate import copy_sealed_inputs, digest
from stage_layer6_attention_hc import rewrite


def stage(source, replay, target):
    if (target.parent != source.parent or replay.parent != source.parent or any(target.iterdir())
            or not target.name.startswith("ie026-a12-layer6-qkvz-noop-")):
        raise ValueError("QKVZ no-op requires fresh sibling scratch")
    for run in (source, replay):
        if (run / "exit-status.txt").read_text().strip() != "0" or not (run / "restored-stream.json").stat().st_size:
            raise ValueError("QKVZ prerequisite did not restore")
    proof = json.loads((source / "assessment.json").read_bytes())
    if (proof["run"] != source.name or proof["exact_probe_off_wires"] != 6
            or proof["exact_decoder_traces"] != 2 or [rank["rank"] for rank in proof["ranks"]] != [0, 1]
            or any(w["first_difference"] != "qkvz" for rank in proof["ranks"] for w in rank["waves"][4:])):
        raise ValueError("QKVZ is not the authenticated open layer-six boundary")
    screen = replay / "results.json"
    if not 0 < screen.stat().st_size <= 1024 * 1024:
        raise ValueError("invalid QKVZ replay receipt size")
    inputs = copy_sealed_inputs(source, target)
    seal(source, json.loads(screen.read_bytes()), target / "observations", 6)
    plans = [Path(f"observations/layer6-gdn-qkvz-plan-rank-{rank}.json") for rank in (0, 1)]
    plan_digests = [digest(target / path) for path in plans]
    inputs.extend(plans)
    boundary = Path("ie026_qwen4_prefill_boundary.py")
    gdn = Path("hooks/gdn.py")
    if not {boundary, gdn} <= set(inputs):
        raise ValueError("QKVZ observers are outside the sealed inputs")
    rewrite(target / boundary, "be08bde2670e02231ed1575679c604b170683cd9063add432a435f5f68aaba32", (
        ('''    if (layer not in (4, 5) or f".layers.{layer}." not in "." + prefix or rows == 2168
            or not (root / f"qsa-layer{layer}-gdn-qkvz-intervene-enabled").is_file()):
        return
    mode = "candidate"
    if layer == 5:''',
         '''    if layer not in (4, 5, 6) or f".layers.{layer}." not in "." + prefix or rows == 2168:
        return
    if layer == 6:
        mode = os.getenv("RADIANCE_DIAGNOSTIC_LAYER6_QKVZ")
        if mode is None:
            return
        if mode not in ("noop", "candidate"):
            raise ValueError("unknown layer-six QKVZ trial mode")
    else:
        if not (root / f"qsa-layer{layer}-gdn-qkvz-intervene-enabled").is_file():
            return
        mode = "candidate"
    if layer == 5:'''),
        ('''    receipt = json.loads(path.read_bytes())
    planned = {p["rows"]: p for p in receipt["geometries"]}''',
         '''    raw = path.read_bytes()
    if layer == 6 and (rank not in (0, 1) or torch.distributed.get_world_size() != 2
                       or hashlib.sha256(raw).hexdigest() != os.getenv(f"RADIANCE_LAYER6_QKVZ_PLAN_RANK{rank}")):
        raise ValueError("layer-six QKVZ plan differs from sealed TP2 replay")
    receipt = json.loads(raw)
    planned = {p["rows"]: p for p in receipt["geometries"]}'''),
        ('''if layer == 5 else {})}), file=out)''', '''if layer in (5, 6) else {})}), file=out)'''),
    ))
    path = target / gdn
    if digest(path) != "53431f7a8a2d5405f0c61da8cc2959230c748b0748573609f00fcfb4e134e0d8":
        raise ValueError("unexpected installed GDN source")
    anchor = 'if any(f".layers.{layer}." in "." + self.prefix for layer in (4, 5)):'
    code = path.read_text()
    if code.count(anchor) != 2:
        raise ValueError("unexpected GDN projection hooks")
    code = code.replace(anchor, anchor.replace("(4, 5)", "(4, 5, 6)"))
    compile(code, str(path), "exec")
    path.write_text(code)
    for name in ("run.sh", "target/compose.yml"):
        path = target / name
        code = path.read_text()
        if code.count(source.name + "-target") != 1:
            raise ValueError("unexpected source QKVZ runner identity")
        code = code.replace(source.name + "-target", target.name + "-target")
        if name.endswith(".yml"):
            anchor = "    environment:\n"
            if code.count(str(source) + "/observations:/radiance-observer") != 1 or code.count(anchor) != 1:
                raise ValueError("unexpected source QKVZ mount or environment")
            code = code.replace(str(source) + "/", str(target) + "/")
            additions = "      RADIANCE_DIAGNOSTIC_LAYER6_QKVZ: noop\n"
            for rank, checksum in enumerate(plan_digests):
                additions += f"      RADIANCE_LAYER6_QKVZ_PLAN_RANK{rank}: {checksum}\n"
            code = code.replace(anchor, anchor + additions)
        path.write_text(code)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )
    (target / "plan-proof.json").write_text(json.dumps({"sealed_plan_sha256_by_rank": plan_digests}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "replay", "target"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    stage(*(path.resolve(strict=True) for path in (args.source, args.replay, args.target)))
