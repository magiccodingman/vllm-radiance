"""Verify current six-wave HC-up capture, then independently certify dense output."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource

import numpy as np

from audit_hc_up_sparse_consensus import operand_weight
from certify_dense_qkvz_frames import partition
from dense_layer2_mlp_operands import ROWS, WEIGHT
from qwen_r9700_lab.bf16_dot_reference import exact_dot_bf16
from qwen_r9700_lab.dense_bf16_certificate import certified_tiles
from replay_dense_qkvz_frames import raw_frame

FROZEN = ("70439a877415cc5a8cefad2417b2aa579e92ffbc47744543b55c93a706a50929",
          "d7a09deab5b24f1982cf6f3060870d778e5c91d71a0b0a20a0c9017eaa576f51")


def authenticate(root):
    obs = root/"observations"
    digest_by_wave = []
    selected = None
    per_rank = []
    for rank in (0,1):
        stream = (obs/f"mlp-family-layer2-rank-{rank}.jsonl").read_bytes()
        if sha256(stream).hexdigest() != FROZEN[rank]:
            raise ValueError("observer changed frozen layer-two MLP history")
        entries = [json.loads(line) for line in stream.splitlines()]
        checks = []
        held = {}
        for wave,rows in enumerate(ROWS):
            rec = json.loads((obs/f"layer2-mlp-hcup-rank{rank}-wave{wave}.json").read_bytes())
            start = rows-2164
            if (rec["weight_sha256"],rec["rank"],rec["rows"],rec["start"],rec["wave"]) != (
                    WEIGHT,rank,rows,start,wave):
                raise ValueError("frame rank, weight or packing differs")
            digests = []
            for stage,width in (("silu",256),("up",8192)):
                receipt=rec[stage]
                path=raw_frame(obs,receipt,f"layer2-mlp-hcup-rank{rank}-case{wave}-{stage}.raw",rows,width)
                packed=np.memmap(path,dtype="<u2",mode="r",shape=(rows,width))
                history=[dict(start=i,stop=min(i+64,2164),sha256=sha256(packed[start+i:start+min(i+64,2164)]).hexdigest())
                         for i in range(0,2164,64)]
                record,=[r for r in entries[wave*10:(wave+1)*10] if r["stage"]=="combine-"+stage]
                if history != record["history"]:
                    raise ValueError("retained dense history disagrees with observer")
                digests.append(receipt["sha256"])
                if wave in (0,4):
                    held[wave,stage]=packed[start:]
            checks.append(digests)
        if not np.array_equal(held[0,"silu"],held[4,"silu"]):
            raise ValueError("solo and mixed operands differ")
        if rank == 0:
            digest_by_wave = checks
            selected = held
        elif checks != digest_by_wave:
            raise ValueError("replicated HC operand or output differs by rank")
        per_rank.append(checks)
    return selected, per_rank


def certify(root, model):
    if not 0 < resource.getrlimit(resource.RLIMIT_AS)[0] <= 1024**3 or len(list(Path("/proc/self/task").iterdir())) != 1:
        raise ValueError("require one CPU thread and at most 1 GiB address space")
    held, receipts = authenticate(root)
    key, weight = operand_weight(model,"layer2-mlp",WEIGHT)
    lhs = held[0,"silu"]
    tally={}
    digest=sha256()
    fallbacks=samples=0
    rng=np.random.default_rng(20261211)
    for offset,out,n in certified_tiles(lhs,weight):
        digest.update(out)
        end=offset+len(out)
        counts=partition(out,held[0,"up"][offset:end],held[4,"up"][offset:end])
        for k,v in counts["word_partition"].items():
            tally[k]=tally.get(k,0)+v
        fallbacks+=n
        r,c=int(rng.integers(len(out))),int(rng.integers(8192))
        if out[r,c] != exact_dot_bf16(lhs[offset+r].tolist(),weight[c].tolist()):
            raise ValueError("exact integer spot check differs")
        samples+=1
    return dict(capture=root.name,reference="vbn4w6qi",key=key,weight=WEIGHT,
                focal_input=sha256(lhs).hexdigest(),canonical= digest.hexdigest(),
                words=lhs.shape[0]*len(weight),word_partition=tally,integer_fallbacks=fallbacks,
                independent_samples=samples,packed_inputs_and_outputs=receipts,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path);p.add_argument("model",type=Path);a=p.parse_args()
    print(json.dumps(certify(a.run,a.model),indent=2))
