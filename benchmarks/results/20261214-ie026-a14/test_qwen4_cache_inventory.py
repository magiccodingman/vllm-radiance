"""Reject artifact additions, deletions, mutations, and symlink substitutions."""

from pathlib import Path
import subprocess
import tempfile
import unittest


RUNNER = Path(__file__).with_name("run_qwen4_cache_pair.sh")


class CacheInventoryTest(unittest.TestCase):
    def test_complete_inventory(self):
        script = """
set -euo pipefail
sudo() { shift; "$@"; }
source "$1"
cd "$2"
mkdir -p cache/a
echo original >cache/a/kernel
echo metadata >"cache/a/model info"
cache_manifest cache >seal
verify_cache cache seal
echo unlisted >cache/extra
! verify_cache cache seal
rm cache/extra
mv cache/a/kernel kernel
! verify_cache cache seal
ln -s ../../kernel cache/a/kernel
! verify_cache cache seal
rm cache/a/kernel
mv kernel cache/a/kernel
verify_cache cache seal
echo changed >cache/a/kernel
! verify_cache cache seal
"""
        with tempfile.TemporaryDirectory() as root:
            subprocess.run(["bash", "-c", script, "_", RUNNER, root], check=True)


if __name__ == "__main__":
    unittest.main()
