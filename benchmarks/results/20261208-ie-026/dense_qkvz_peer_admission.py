"""Single-wave rendezvous for the archived peer-prefill/focal-verification overlap."""
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import time
from urllib.parse import urlsplit


ARM = "dense-peer-first.arm"
SIGNAL = "dense-peer-prefill.json"


def signal_prefill(root, rank, positions, digest):
    """Run on the observed peer-only prefill; the focal request is still on the client."""
    if rank != 0:
        return
    salt = (root / ARM).read_text()
    if not re.fullmatch("[0-9a-f]{32}", salt):
        raise ValueError("invalid peer admission nonce")
    if any(row != list(range(128)) for row in positions) or not positions:
        raise ValueError("peer-only admission did not start at logical token zero")
    stamp = dict(salt=salt, rows=128, rank=rank, stage="layer0-entry",
                 monotonic_ns=time.monotonic_ns(), peer_hidden_sha256=digest())
    pending = root / (SIGNAL + ".pending")
    with pending.open("x") as out:
        json.dump(stamp, out)
    os.link(pending, root / SIGNAL)
    pending.unlink()


def request_completion(root, salt, name, body, url, barrier, request_json, *, scheduler=False):
    """Warm the focal TCP connection and release its identical JSON body on GPU admission."""
    if name == "peer":
        barrier.wait(5)
        return request_json("POST", url, body, timeout=70)
    parsed = urlsplit(url)
    if (name != "focal" or (parsed.scheme, parsed.hostname, parsed.port, parsed.path) !=
            ("http", "127.0.0.1", 18746, "/v1/completions")):
        raise ValueError("peer admission is restricted to the isolated local witness")
    data = json.dumps(body).encode()
    connection = HTTPConnection(parsed.hostname, parsed.port, timeout=70)
    armed = False
    try:
        connection.connect()
        if (root / SIGNAL).exists():
            raise ValueError("stale peer admission signal")
        with (root / ARM).open("x") as out:
            armed = True
            out.write(salt)
        barrier.wait(5)
        deadline = time.monotonic() + 5
        while not (root / SIGNAL).exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("peer prefill admission was not observed")
            time.sleep(.00025)
        signal = json.loads((root / SIGNAL).read_bytes())
        if scheduler:
            from dense_qkvz_scheduler_admission import PEER
            valid = (signal["stage"] == "scheduler-commit" and signal["rank"] is None
                     and signal["peer_prompt_sha256"] == PEER)
        else:
            valid = (signal["stage"] == "layer0-entry" and signal["rank"] == 0
                     and re.fullmatch("[0-9a-f]{64}", signal["peer_hidden_sha256"]))
        if signal["salt"] != salt or signal["rows"] != 128 or not valid:
            raise ValueError("unmatched peer admission signal")
        sent_ns = time.monotonic_ns()
        connection.request("POST", parsed.path, body=data, headers={"Content-Type":"application/json"})
        with (root / "dense-focal-send.json").open("x") as out:
            json.dump(dict(salt=salt, body_sha256=sha256(data).hexdigest(),
                           peer_to_focal_ns=sent_ns - signal["monotonic_ns"]), out)
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"focal completion failed with HTTP {response.status}")
        return json.loads(response.read())
    finally:
        connection.close()
        if armed:
            (root / ARM).unlink(missing_ok=True)
