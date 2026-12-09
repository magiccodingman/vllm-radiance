"""Certify and replay seven native HC-up gate substitutions on authenticated operands."""
import argparse
from hashlib import sha256
from pathlib import Path
import json

import torch
from hc_up_gate_mix_screen import comparison
from hc_up_native_capture_audit import read, words
from qwen_r9700_lab.linear_policy_evidence import certify_tiled_fp64_bf16_projection
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from vllm.models.qwen4_exp.amd.ops.hc import hc_gate_mix


def fingerprint(value):
    return sha256(words(value.detach().cpu()).numpy().tobytes()).hexdigest()


@torch.inference_mode()
def screen(root, evidence, payload_root):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201":
        raise ValueError("expected one isolated gfx1201 device")
    results = []
    for row in evidence["ranks"]:
        rank = row["rank"]
        w, digest = read(root, f"hc-gemm-weight-rank{rank}.pt", 5 << 20)
        if digest != row["weight_capture_sha256"] or w.shape != (8192,256):
            raise ValueError("native weight custody changed")
        focal = torch.tensor(row["disputed_rows"])
        operands = []
        for offset, receipt in enumerate(row["placements"]):
            m = 1737 + offset
            prefix = f"1-device-a-resume-rank{rank}-m{m}.pt"
            gate, dg = read(root, f"hc-gemm-{prefix}", 32 << 20)
            native, dn = read(root, f"hc-native-{prefix}", 40 << 20)
            if ((dg, dn) != (receipt["gate_capture_sha256"], receipt["native_capture_sha256"])
                    or gate["spans"] != [(offset,m)]):
                raise ValueError("native gate frame custody changed")
            indices = focal + offset
            operands.append((indices, gate, native))
        (indices_a, left, l_native), (indices_b, right, r_native) = operands
        x = left["lowrank"][indices_a]
        if (not torch.equal(words(x),words(right["lowrank"][indices_b]))
                or not torch.equal(words(l_native["normalized"][indices_a]),words(r_native["normalized"][indices_b]))):
            raise ValueError("canonical intervention requires identical source operands")
        exact, cert = certify_tiled_fp64_bf16_projection(x,w,output_tile=2048)
        arms = []
        for i, (indices, gate, native) in enumerate(operands):
            m = len(gate["gate"])
            x_full, g_full, n_full = [x.cuda() for x in (gate["lowrank"], gate["gate"], native["normalized"])]
            stock_projection = rocm_unquantized_gemm_impl(x_full,w.cuda())
            stock_mix = hc_gate_mix(n_full,g_full,4)
            frozen_projection = comparison(stock_projection[i:],g_full[i:])
            frozen_mix = comparison(stock_mix,native["mixed"].cuda())
            if frozen_projection["words"] or frozen_mix["words"]:
                raise ValueError("frozen native operator control changed")
            modified = g_full.clone()
            modified[indices.cuda()] = exact.cuda()
            outcome = hc_gate_mix(n_full,modified,4)
            changed = words(outcome.cpu()) != words(stock_mix.cpu())
            if set(torch.where(changed.any(dim=1))[0].tolist()) - set(indices.tolist()):
                raise ValueError("gate substitution modified an unselected row")
            payload = dict(indices=indices, replacement=exact, rank=rank,m=m,
                           lowrank_sha256=fingerprint(gate["lowrank"]),
                           gate_sha256=fingerprint(gate["gate"]),
                           normalized_sha256=fingerprint(native["normalized"]),
                           weight_sha256=fingerprint(w),
                           expected_output_sha256=fingerprint(outcome))
            # The first device seals the private payload; the second verifies it.
            dest = payload_root / f"rank{rank}-m{m}.pt"
            if dest.exists():
                prior = torch.load(dest,weights_only=True)
                if any(not torch.equal(words(v),words(prior[k])) if v.dtype == torch.bfloat16 else not torch.equal(v,prior[k])
                       for k,v in payload.items() if isinstance(v,torch.Tensor)) or any(
                           prior[k]!=v for k,v in payload.items() if not isinstance(v,torch.Tensor)):
                    raise ValueError("second-device substitution disagrees with sealed payload")
            else:
                torch.save(payload,dest)
            arms.append((outcome[indices.cuda()],dict(
                m=m,frozen_projection=frozen_projection,frozen_mix=frozen_mix,
                stock_to_canonical=comparison(stock_mix,outcome),expected_output_sha256=payload["expected_output_sha256"])))
        across = comparison(arms[0][0],arms[1][0])
        if across["words"]:
            raise ValueError("canonical native mix changed under placement")
        results.append(dict(rank=rank,focal_rows=focal.tolist(),certificate=cert,
                            canonical_focal_placement=across,arms=[a[1] for a in arms]))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("payloads", type=Path)
    args = parser.parse_args()
    print(json.dumps(screen(args.captures, json.loads(args.evidence.read_text()), args.payloads), indent=2))
