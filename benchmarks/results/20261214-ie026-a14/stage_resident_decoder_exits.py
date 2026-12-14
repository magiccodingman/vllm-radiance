"""Stage the two approved decoder exit sets in the pinned Qwen4 observer."""

import argparse
from hashlib import sha256
from pathlib import Path


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
raw = args.source.read_bytes()
if sha256(raw).hexdigest() != "0cdfdea64d52e3c1466d8bd61c83303b6ffd37cff33cbd226c685cbd33198249":
    raise ValueError("Unexpected decoder observer identity")
anchor = '            if 26 <= layer_idx <= 28:\n'
source = raw.decode()
if source.count(anchor) != 1:
    raise ValueError("Unexpected decoder exit sample anchor")
source = source.replace(anchor,
    '            from vllm.v1.worker.gpu.radiance_grouped_observer import captures_decoder_exit\n'
    '            if captures_decoder_exit(layer_idx):\n')
compile(source, str(args.output), "exec")
with args.output.open("x") as output:
    output.write(source)
