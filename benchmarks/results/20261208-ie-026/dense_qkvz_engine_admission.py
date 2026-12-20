"""Coordinate one authentic peer/focal pair at two consecutive native dispatch boundaries."""
from hashlib import sha256
import json
from pathlib import Path
from queue import Empty
import re
import time

from dense_qkvz_scheduler_admission import ARM, SIGNAL, PEER, publish

FOCAL = "8695f64dc84c36a4201adc39f9edf56eae495fd8a78639b3bdd9469634dfb160"


def classify(native, nonce):
    req, _ = native
    match = re.fullmatch(f"cmpl-ie026-a11-mixed-(peer|focal)-{nonce}-0-[0-9a-f]{{8}}", req.request_id)
    if not match:
        raise ValueError("unmatched native request ID")
    name = match[1]
    expected, length = (PEER, 128) if name == "peer" else (FOCAL, 2164)
    if len(req.prompt_token_ids) != length:
        raise ValueError("unexpected native request length")
    ids = list(req.prompt_token_ids)
    if any(type(x) is not int or x < 0 for x in ids):
        raise ValueError("malformed native token")
    if sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest() != expected:
        raise ValueError("wrong native request tokens")
    return name


def dispatch(core, typ, native, root, add):
    original = core._ie026_stock_client
    if typ != add or not (root / ARM).is_file():
        return original(typ, native)
    if (root / SIGNAL).is_file() or getattr(core, "_ie026_pair", None) is not None:
        raise ValueError("unexpected ADD after admission pair")
    nonce = (root / ARM).read_text()
    if not re.fullmatch("[0-9a-f]{32}", nonce):
        raise ValueError("invalid armed nonce")
    first = classify(native, nonce)
    if core.has_work() or core._deferred_inputs or not core.is_running():
        raise ValueError("peer pair requires an idle isolated engine")
    try:
        next_type, second = core.input_queue.get(timeout=5)
    except Empty as exc:
        raise TimeoutError("second authentic request did not arrive in five seconds") from exc
    if next_type != add:
        original(next_type, second)
        raise ValueError("admission interrupted before pair was complete")
    other = classify(second, nonce)
    if first == other:
        raise ValueError("duplicate member of admission pair")
    reqs = {first:native, other:second}
    core._ie026_pair = (nonce, reqs["focal"], time.monotonic())
    publish(root / "dense-engine-peer-admitted.json",dict(nonce=nonce, received=[first,other],
            first_dispatched=reqs["peer"][0].request_id, deferred=reqs["focal"][0].request_id))
    return original(add, reqs["peer"])


def release(core, root, add):
    state = getattr(core, "_ie026_pair", None)
    if state is None:
        return
    nonce, native, start = state
    if time.monotonic()-start > 5 or not core.is_running():
        raise TimeoutError("deferred focal exceeded admission budget or engine stopped")
    if not (root / ARM).exists() or (root / ARM).read_text() != nonce:
        raise ValueError("stale or removed focal nonce")
    signal = json.loads((root / SIGNAL).read_bytes())
    if (signal["salt"],signal["stage"],signal["rows"],signal["peer_prompt_sha256"]) != (
            nonce,"scheduler-commit",128,PEER):
        raise ValueError("focal release requires matched peer-only prefill")
    with core.aborts_queue.mutex:
        if core.aborts_queue.queue:
            raise ValueError("pending cancellation before focal release")
    if not core.input_queue.empty() or core._deferred_inputs:
        raise ValueError("unexpected queued control before focal release")
    core._ie026_pair = None
    publish(root / "dense-engine-focal-admitted.json", dict(nonce=nonce, dispatched=native[0].request_id,
            since_pair_ns=int((time.monotonic()-start)*1e9)))
    return core._ie026_stock_client(add, native)


def send_pair(root, salt, name, body, url, barrier, request_json):
    if name == "peer":
        barrier.wait(5)
        return request_json("POST",url,body,timeout=70)
    if name != "focal" or url != "http://127.0.0.1:18746/v1/completions":
        raise ValueError("unexpected paired admission request")
    with (root / ARM).open("x") as arm:
        arm.write(salt)
    try:
        barrier.wait(5)
        return request_json("POST",url,body,timeout=70)
    finally:
        (root / ARM).unlink(missing_ok=True)
