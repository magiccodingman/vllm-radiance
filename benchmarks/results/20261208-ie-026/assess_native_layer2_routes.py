"""Verify six native top-eight decisions per TP rank on the sealed mixed workload."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from dense_layer2_moe_capture import ROWS
from native_layer4_routes import digest
from replay_layer4_native_routes import compare_rows


def matrix(obs, stem, name, rows, rec):
    path = obs / f"{stem}-{name}.raw"
    if (rec["file"] != path.name or path.is_symlink() or not path.is_file()
            or path.stat().st_size != rows * 8 * 2 or path.stat().st_mode & 0o077):
        raise ValueError("wrong native routing matrix layout or custody")
    values = np.fromfile(path, dtype="<i2" if name == "ids" else "<u2").reshape(rows,8)
    if (digest(values), digest(values[-2164:]), digest(values[:-2164])) != (
            rec["sha256"], rec["focal"], rec["peer"]):
        raise ValueError("native routing matrix differs from receipt")
    if name == "ids" and (values.min()<0 or values.max()>=256
                         or np.any(np.diff(np.sort(values,axis=1),axis=1)==0)):
        raise ValueError("invalid top-eight expert membership")
    if name == "weights" and np.any(values>0x3f80):
        raise ValueError("invalid BF16 route weight")
    return values


def assess(root, certificate, expected_digest):
    raw = certificate.read_bytes()
    if sha256(raw).hexdigest() != expected_digest:
        raise ValueError("unexpected router certificate")
    plans = json.loads(raw)["sites"]["router"]
    obs = root/"observations"
    stems = {f"native-layer2-route-rank{r}-wave{w}" for r in range(2) for w in range(6)}
    if {p.stem for p in obs.glob("native-layer2-route-*.json")} != stems:
        raise ValueError("incomplete native routing receipt set")
    all_ranks = []
    summaries = []
    for rank in range(2):
        plan = plans[str(rank)]
        if plan["rank"] != rank or plan["site"]!="router":
            raise ValueError("incorrect certificate rank or site")
        frames = []
        for wave,rows in enumerate(ROWS):
            stem = f"native-layer2-route-rank{rank}-wave{wave}"
            rec = json.loads((obs/f"{stem}.json").read_bytes())
            if ((rec["rank"],rec["wave"],rec["rows"],rec["peer_rows"],rec["token_slots"])
                    != (rank,wave,rows,rows-2164,8) or rec["weight_on_input"] is not False
                    or rec["packed_logits"] != plan["packed"][wave][1]):
                raise ValueError("native decision does not bind the certified score frame")
            frames.append(tuple(matrix(obs,stem,key,rows,rec[key]) for key in ("ids","weights")))
        if any(not np.array_equal(frames[a][k],frames[b][k])
               for a,b in ((0,1),(0,2),(4,5)) for k in range(2)):
            raise ValueError("repeat drift in native decisions")
        result = compare_rows(frames[0],tuple(v[-2164:] for v in frames[4]))
        all_ranks.append([(digest(ids),digest(weights)) for ids,weights in frames])
        summaries.append(result)
    if all_ranks[0] != all_ranks[1]:
        raise ValueError("replicated TP router decisions differ between ranks")
    return {"capture": root.name,"certificate_sha256":expected_digest,
            "stock_solo_vs_mixed":summaries[0],"all_rank_frame_digests":all_ranks,
            "scope":"Native consumed routes at layer 2. Canonical score substitution and serving effects require separate checks."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture",type=Path)
    parser.add_argument("certificate",type=Path)
    parser.add_argument("certificate_sha256")
    args = parser.parse_args()
    print(json.dumps(assess(args.capture,args.certificate,args.certificate_sha256),indent=2))
