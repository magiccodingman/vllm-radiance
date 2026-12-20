#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
hipcc --offload-arch=gfx1201 -O3 -fPIC -shared -x hip "$root/projection.hip" -o "${1:?output shared library path}"
