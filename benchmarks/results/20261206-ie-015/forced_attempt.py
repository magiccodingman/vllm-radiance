"""Run one preserved two-peer forced history with optional deferred diagnostics."""
import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from threading import Barrier, Event, Thread
import time
from types import SimpleNamespace

from check_qwen4_host_kv_retention import post
from run_qwen4_hostkv_repeatability import complete, reset
from qwen_r9700_lab.diagnostic_contract import authenticate, seal, write_private
from qwen_r9700_lab.forced_history import ForcedHistory
from qwen_r9700_lab.natural_telemetry import SCHEDULE, exact_native_id


def observe_peer(process, peer, trigger):
    for line in process.stdout:
        if SCHEDULE not in line:
            continue
        scheduled = ast.literal_eval(line.split(SCHEDULE, 1)[1].strip())
        if any(exact_native_id(row["request"], peer)
               and row["before"] == 10880 and row["drafts"] == 0 for row in scheduled):
            trigger.set()
            return


def main(dest, source, target, label, peer_rows, container=None):
    witness = json.loads(source.read_text())
    authenticate(witness)
    reference, = (row for row in map(json.loads, target.read_text().splitlines())
                  if (row["arm"], row["repeat"]) == ("device-b", 1))
    args = SimpleNamespace(endpoint="http://127.0.0.1:18746", model=witness["fixture"]["model"])
    keys = [secrets.token_hex(8) for _ in range(2)]
    histories = []
    plan_path = dest / "captures/ie015-plan.json"
    reset(args.endpoint, True)
    for peer, key in enumerate(keys):
        complete(args, witness["prompt_ids"]["primer"], key)
        prefix, suffix = witness["prompt_ids"]["peers"][peer], reference["outputs"][peer]["ids"]
        histories.append(ForcedHistory(tuple(prefix), tuple(suffix)))
        write_private(dest / "history" / f"{key}.json", seal({"prefix": prefix, "suffix": suffix}))
    if label.startswith("on-"):
        length = len(histories[0].prefix)
        offset = int(os.environ.get("IE015_PROBE_OFFSET", str(length - 10881)))
        if not 0 <= offset < length - 10880:
            raise ValueError("probe offset lies outside the device-resumed prefill")
        plan = {"attempt": label, "geometry": {
            "focal": "ie004-" + keys[0], "peer": "ie004-" + keys[1],
            "computed": 10880, "focal_rows": length - 10880, "peer_rows": peer_rows,
            "position": 10880 + offset,
        }}
        write_private(plan_path, plan)
    barrier = Barrier(2)
    trigger = Event()
    monitor = None
    observer = None
    if container:
        monitor = subprocess.Popen(
            ["docker", "logs", "--follow", "--since", datetime.now(timezone.utc).isoformat(), container],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        observer = Thread(target=observe_peer, args=(monitor, "ie004-" + keys[1], trigger), daemon=True)
        observer.start()

    def run(index):
        history = histories[index]
        barrier.wait(timeout=10)
        if index == 0:
            if monitor is None:
                time.sleep(.002)
            elif not trigger.wait(12):
                raise TimeoutError("the native peer prefill was not observed")
        response = post(args.endpoint, "/v1/completions", {
            "model": args.model, "prompt": list(history.prefix), "request_id": "ie004-" + keys[index],
            "cache_salt": keys[index], "temperature": 0, "max_tokens": 6,
            "ignore_eos": True, "return_token_ids": True,
        })
        choice, = response["choices"]
        return {"key": keys[index], "history_sha256": history.sha256, "tokens": choice["token_ids"],
                "wire_text": choice["text"], "finish": choice["finish_reason"],
                "exact": choice["token_ids"] == list(history.suffix[:6]),
                "cached": response["usage"]["prompt_tokens_details"]["cached_tokens"]}

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            rows = list(pool.map(run, (0, 1)))
        print(json.dumps(rows))
        if label.startswith("on-"):
            post(args.endpoint, "/v1/completions", {
                "model": args.model, "prompt": [histories[0].prefix[0]],
                "request_id": "ie015-drain-" + label, "temperature": 0, "max_tokens": 1,
            })
        if not all(row["exact"] and row["cached"] == 10880 for row in rows):
            raise ValueError("forced peer or device prefix fidelity failed")
    finally:
        if monitor is not None:
            monitor.terminate()
            try:
                monitor.wait(timeout=3)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait(timeout=3)
            observer.join(timeout=3)
        plan_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), sys.argv[4], int(sys.argv[5]), *sys.argv[6:])
