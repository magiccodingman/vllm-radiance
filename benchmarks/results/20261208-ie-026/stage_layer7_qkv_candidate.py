"""Stage focal-only layer-seven QKV substitution after a verified serving no-op."""

import argparse
import json
from pathlib import Path

from assess_layer7_qsa_capture import assess
from stage_layer5_staged_candidate import copy_sealed_inputs, digest
from stage_layer6_attention_hc import rewrite
from stage_layer7_qkv_noop import OBSERVER


def stage(noop, frozen, target):
    if (noop.parent != frozen.parent or target.parent != noop.parent
            or any(target.iterdir()) or not target.name.startswith("ie026-a12-layer7-qkv-candidate-")):
        raise ValueError("candidate requires fresh sibling scratch")
    for run in (noop, frozen):
        if (run / "exit-status.txt").read_text().strip() != "0" or not (
            run / "restored-stream.json"
        ).stat().st_size:
            raise ValueError("QKV prerequisite did not restore")
    proof = assess(noop, frozen, noop=True)
    (target / "noop-proof.json").write_text(json.dumps(proof, indent=2) + "\n")
    inputs = copy_sealed_inputs(noop, target)
    rewrite(target / OBSERVER, digest(noop / OBSERVER), (
        ("        before = mix_digest(output)\n"
         "        output[start:start + 2164].copy_(output[start:start + 2164].clone())\n"
         "        after = mix_digest(output)\n"
         "        if before != after:\n"
         '            raise ValueError("layer-seven QKV no-op changed the packed output")',
         '''        output[start:start + 2164].copy_(focal)
        after = mix_digest(output[start:start + 2164])
        if after != plan["canonical_sha256"] or (start and mix_digest(output[:start]) != peer_sha256):
            raise ValueError("layer-seven candidate changed the peer or missed the sealed focal result")'''),
        ('f"layer7-qkv-noop-rank{rank}.jsonl"', 'f"layer7-qkv-candidate-rank{rank}.jsonl"'),
        ('"before": before,\n                              "after": after,',
         '"peer_sha256": peer_sha256,\n                              "after": after,'),
    ))
    for name in ("run.sh", "target/compose.yml"):
        path = target / name
        code = path.read_text()
        if code.count(noop.name + "-target") != 1:
            raise ValueError("unexpected candidate runner identity")
        code = code.replace(noop.name + "-target", target.name + "-target")
        if name.endswith(".yml"):
            if code.count(str(noop) + "/observations:/radiance-observer") != 1:
                raise ValueError("unexpected candidate observation mount")
            code = code.replace(str(noop) + "/", str(target) + "/")
        path.write_text(code)
    (target / "target/inputs.sha256").write_text(
        "".join(f"{digest(target / path)}  {target / path}\n" for path in inputs)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("noop", "frozen", "target"):
        parser.add_argument(name, type=Path)
    stage(*(path.resolve(strict=True) for path in vars(parser.parse_args()).values()))
