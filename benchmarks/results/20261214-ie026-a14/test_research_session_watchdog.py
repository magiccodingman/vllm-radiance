"""Check inherited lease retention during simulated wrapper death."""

import fcntl
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import unittest


WATCHDOG = Path(__file__).with_name("research_session_watchdog.sh")


def wait_file(path, limit=8):
    until = time.monotonic() + limit
    while not path.exists():
        if time.monotonic() >= until:
            raise TimeoutError(path)
        time.sleep(0.02)


class WatchdogTest(unittest.TestCase):
    def test_live_pid_requires_matching_start_identity(self):
        script = """
set -eu
source "$1"
pid=$$
identity=$(awk '{print $22}' "/proc/$pid/stat")
research_parent_alive "$pid" "$identity"
! research_parent_alive "$pid" "$((identity + 1))"
"""
        subprocess.run(["bash", "-c", script, "_", WATCHDOG], check=True)

    def test_orphan_recovery_owns_lease_until_receipt(self):
        script = """
set -eu
source "$1"
root=$2
exec 9>"$root/lease"
flock -n 9
identity=$(awk '{print $22}' "/proc/$$/stat")
emergency_stop() { :; }
restore() {
  touch "$root/recovering"
  while [[ ! -e "$root/allow-finish" ]]; do sleep 0.02; done
  echo "$1" >"$root/exit-status.txt"
}
watch_research_session "$$" "$identity" "$((SECONDS + 60))" "$root" 0.02 &
echo "$!" >"$root/watchdog-pid"
while :; do sleep 0.02 9>&-; done
"""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            process = subprocess.Popen(["bash", "-c", script, "_", WATCHDOG, root])
            watcher = None
            try:
                wait_file(root / "watchdog-pid")
                watcher = int((root / "watchdog-pid").read_text())
                process.kill()
                process.wait(timeout=3)
                wait_file(root / "recovering")
                with (root / "lease").open("r+") as lease:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    (root / "allow-finish").touch()
                    wait_file(root / "exit-status.txt")
                    deadline = time.monotonic() + 3
                    while True:
                        try:
                            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except BlockingIOError:
                            if time.monotonic() >= deadline:
                                raise
                            time.sleep(0.02)
                self.assertEqual((root / "exit-status.txt").read_text().strip(), "125")
            finally:
                (root / "allow-finish").touch()
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=3)
                if watcher and not (root / "exit-status.txt").exists():
                    try:
                        os.kill(watcher, signal.SIGTERM)
                    except ProcessLookupError:
                        pass


if __name__ == "__main__":
    unittest.main()
