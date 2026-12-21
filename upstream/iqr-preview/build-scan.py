"""Generate the scan-only experimental Dockerfile from the stock overlay."""

import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
text = (root / "Dockerfile.patch").read_text()
anchor = " && python /opt/patches/prepare_r4d.py "
if text.count(anchor) != 1 or text.count("RUN apt-get update") != 1:
    sys.exit("overlay anchor drift")
text = text.replace(
    "RUN apt-get update",
    "COPY upstream/iqr-preview/gdn211.patch /tmp/gdn211.patch\nRUN apt-get update",
)
text = text.replace(
    anchor,
    r""" && cd /tmp/radiance-maintained \
 && echo "b36561e7c4dce9132f0b9d9796a28b0e10146265dc2212fbc9c30e05e379518f  libr4d/r4d_gdn_chunk_scan_k128_v128_c64_bf16.hip" | sha256sum -c - \
 && patch -p1 --fuzz=0 < /tmp/gdn211.patch \
 && cd /tmp/libr4d \
"""
    + anchor,
)
print(text)
