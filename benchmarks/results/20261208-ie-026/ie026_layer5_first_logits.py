"""Private first-completion logits and head capture on the frozen serving panel."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re


REQUEST = re.compile(r"cmpl-ie026-a11-mixed-(focal|peer)-[0-9a-f]{32}-0(?:-[0-9a-f]{8})?")
VOCABULARY = 248320
HIDDEN_WIDTH = 2048
PROMPT_END = {"focal": 2163, "peer": 127}
WAVES = frozenset(f"{arm}-{index}" for arm in ("solo", "grouped") for index in range(3))


def capture(batch, logits, hidden, sharded):
    location = os.getenv("RADIANCE_DIAGNOSTIC_LAYER5_LOGITS")
    if not location:
        return
    root = Path(location)
    marker = root / "wave"
    if not marker.is_file():
        return
    wave = marker.read_text().strip()
    if wave not in WAVES:
        raise ValueError("unrecognized private logit capture wave")
    requests = [(index, REQUEST.fullmatch(name)) for index, name in enumerate(batch.req_ids)]
    if not any(match for _, match in requests):
        return

    import torch

    rank = torch.distributed.get_rank()
    rows = len(batch.logits_indices)
    if (sharded or torch.distributed.get_world_size() != 2 or rank not in (0, 1)
            or tuple(hidden.shape) != (rows, HIDDEN_WIDTH)
            or (rank == 0 and logits is None)
            or (logits is not None and tuple(logits.shape) != (rows, VOCABULARY))):
        raise ValueError("private layer-five probe requires full-vocabulary TP2 sample rows")
    splits = batch.cu_num_logits_np
    if len(splits) != len(requests) + 1 or splits[0] != 0 or splits[-1] != rows:
        raise ValueError("private logit row ownership changed")
    for index, match in requests:
        if match is None:
            continue
        role = match.group(1)
        if role == "peer" and wave.startswith("solo-"):
            raise ValueError("unexpected peer during solo logit capture")
        left, right = map(int, splits[index:index + 2])
        for row in range(left, right):
            slot = int(batch.logits_indices[row])
            if int(batch.positions[slot]) != PROMPT_END[role]:
                continue
            if right - left != 1:
                raise ValueError("first completion row overlaps verifier rows")
            arrays = {"head": hidden[row]}
            if rank == 0:
                arrays["logits"] = logits[row]
            receipt = {"rank": rank, "wave": wave, "role": role,
                       "position": PROMPT_END[role], "consumed": int(batch.input_ids[slot]),
                       "surfaces": {}}
            stem = f"{wave}-{role}-rank{rank}"
            for surface, value in arrays.items():
                data = value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
                if not 0 < len(data) <= 2 * 1024**2:
                    raise ValueError("private logit row exceeded the artifact bound")
                filename = f"{stem}-{surface}.raw"
                fd = os.open(root / filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as out:
                    out.write(data)
                receipt["surfaces"][surface] = {"file": filename, "sha256": sha256(data).hexdigest(),
                                                "words": value.numel(), "dtype": str(value.dtype)}
            fd = os.open(root / f"{stem}.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as out:
                json.dump(receipt, out)
