"""Bind both independent native replay processes to the full certified projection matrices."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def verify(run):
    raw=(run/"results.jsons").read_text().strip()
    parser=json.JSONDecoder()
    first, end=parser.raw_decode(raw)
    results=[first,json.loads(raw[end:].strip())]
    cert=(run/"certificate.json").read_bytes()
    reference=json.loads(cert)
    if (sha256(cert).hexdigest()!="ef47f724f9756253583d112af217e27adcd64fcb77e420c5fdd2954fd9864b37"
            or (run/"exit-status.txt").read_text().strip()!="0"):
        raise ValueError("CPU reference or replay exit differs")
    for rank, report in enumerate(results):
        if set(report)!=set(reference["sites"]):
            raise ValueError("missing or unexpected native site")
        for site,record in report.items():
            expected=reference["sites"][site][str(rank)]
            if (record["rank"]!=rank or len(expected["packed"])!=6
                    or record["packed_native_outputs"]!=[p[1] for p in expected["packed"]]):
                raise ValueError("packed native output differs")
    restoration=json.loads((run/"restored-stream.json").read_bytes())
    if not restoration["done"] or restoration["finish_events"]!=1 or restoration["content_chunks"]<1:
        raise ValueError("stream restoration incomplete")
    return dict(run=run.name,capture=reference["capture"],certificate_sha256=sha256(cert).hexdigest(),
                implementation_manifest_sha256=sha256((run/"inputs.sha256").read_bytes()).hexdigest(),
                replays=results,restored_stream=restoration)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    print(json.dumps(verify(args.run),indent=2))
