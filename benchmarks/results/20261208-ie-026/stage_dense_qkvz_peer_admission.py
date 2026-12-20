"""Stage the opt-in first-group rendezvous on the exact two archived scripts."""
from hashlib import sha256
from pathlib import Path
import argparse


def stage(source, destination, old, new, digest):
    data = source.read_bytes()
    if sha256(data).hexdigest() != digest or data.decode().count(old) != 1:
        raise ValueError(f"peer-admission staging anchor changed in {source}")
    result = data.decode().replace(old, new)
    compile(result, str(destination), "exec")
    with destination.open("x") as out:
        out.write(result)


def main():
    p = argparse.ArgumentParser()
    for name in ("observer", "new_observer", "client", "new_client"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    old = "    rows = positions.shape[-1]\n    if rows not in (MIXED_ROWS if mixed else POSITIONS):"
    new = '''    rows = positions.shape[-1]
    if layer == 0 and stage == "entry" and rows == 128 and (root / "dense-peer-first.arm").is_file():
        import torch
        from dense_qkvz_peer_admission import signal_prefill
        if sequence_parallel or torch.cuda.is_current_stream_capturing() or value.shape[0] != 128:
            raise ValueError("unexpected peer prefill at the diagnostic rendezvous")
        if torch.distributed.get_rank() == 0:
            signal_prefill(root, 0, positions.reshape(-1,128).detach().cpu().tolist(), lambda: mix_digest(value))
    if rows not in (MIXED_ROWS if mixed else POSITIONS):'''
    stage(a.observer,a.new_observer,old,new,"5e91676bfb41b5449493fd01052bdf0fff0091ed2e3bf77483b27b4fd854b4c8")
    old = '''    start.wait(5)
    result=request_json("POST",base+"/v1/completions",body,timeout=70)'''
    new = '''    from os import getenv
    control=getenv("RADIANCE_DENSE_FIRST_GROUP_ADMISSION")
    if control:
        from dense_qkvz_peer_admission import request_completion
        if args.solo or not args.long or output.name != "0.json" or output.parent.name != "grouped":
            raise ValueError("peer admission requires the first original long grouped submission")
        result=request_completion(Path(control),salt,name,body,base+"/v1/completions",start,request_json)
    else:
        start.wait(5)
        result=request_json("POST",base+"/v1/completions",body,timeout=70)'''
    stage(a.client,a.new_client,old,new,"b4d5cc5ea70338ab3def91e1654a96385e7da28b1bc4c3ad804beca423b93676")


if __name__ == "__main__":
    main()
