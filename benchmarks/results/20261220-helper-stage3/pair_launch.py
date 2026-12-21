"""Run two independent preview workers in the same guarded resource envelope."""
import os
import signal
import subprocess
import sys
import time


def stop(*unused):
    raise SystemExit(143)


def main():
    signal.signal(signal.SIGTERM, stop)
    children = []
    try:
        for index in (0, 1):
            env = os.environ.copy()
            env.update(ROCR_VISIBLE_DEVICES=str(index),
                       VLLM_CACHE_ROOT=f"/cache/vllm-solo-{index}",
                       VLLM_PORT=str(29000 + 100 * index))
            children.append(subprocess.Popen(
                [sys.executable, "/preview/api_worker.py", *sys.argv[1:], "--port", str(8000 + index)],
                env=env, start_new_session=True,
            ))
        while all(child.poll() is None for child in children):
            time.sleep(1)
        raise SystemExit("one standalone worker exited")
    finally:
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        deadline = time.monotonic() + 12
        for child in children:
            try:
                child.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


if __name__ == "__main__":
    main()
