"""Temporary layer-2 QKVZ causal probe for the explicitly marked six-wave dense HC-up history."""

from hashlib import sha256
import json
import time

ROWS = (2164, 2164, 2164, 2168, 2292, 2292)
WEIGHT = (
    "e0838b10900d048e3efd9f1e4ca4dc1297292ecc8b3076fc02115cfdf674792a",
    "727a079c0040fe13fab6f1ad6a453b2a1fcb8d32e1e84ebdaab7099d31e1e8f4",
)
CANONICAL = (
    "665e7f2ee621fbd4babedc31d1da9fcfb1232126ce9a2d5731b1714f8eb6f858",
    "2501af9fb1517ada04bf857e58c7dd68ac1d937586eb65a52edd0e71152e7814",
)
INPUT = (
    "c3e81a97e0219db6206361abf8e990d1f1c42cc24dc7063f7c6f8852b8f413d0",
    "ad9390d5309f20a49f53289f79b248ba798b0b6f8abea066f831ec1ba629600a",
    "4df1075ccedfd0eb6629228c073d0c51710d02f982d3b9e1edca4332548995de",
)
STOCK = (
    (
        "725a8357d2e0149c818571272e10cc18f9bc5cd30ec420b5558eb7f86e4770f3",
        "37c2b6e9c5d08c3aba5377207f3cf6683197e06d696ac8657c7b2adb2deee0ca",
        "462549639452a35f663b220861a2118c5011d9958dee0a89da9da173898dd4ea",
    ),
    (
        "e467d13110d537f91f99c44073075e1cd2cb537aa42c1389f4648882a5b26e33",
        "f9528628ea214265c78946b1ac4ee3a826138226753a2882f9dadafabd606aef",
        "cc0e96901083fa2af4ede2fab1498ba70b36aed56eedd6f672ebb06b73909ce6",
    ),
)
MARKER = "dense-qkvz-substitution.json"
_seen = 0
_sealed_arm = None


def admit(arm, rank, wave, rows, start, observed, now):
    if (
        set(arm) != {"mode", "reference", "expires_unix"}
        or arm["mode"] not in ("noop", "apply")
        or arm["reference"] != list(CANONICAL)
        or type(arm["expires_unix"]) is not int
        or not now < arm["expires_unix"] <= now + 1500
    ):
        raise ValueError("unsealed or expired QKVZ intervention")
    if (
        rank not in (0, 1)
        or wave not in range(6)
        or rows != ROWS[wave]
        or start != rows - 2164
    ):
        raise ValueError("QKVZ rank, wave or placement differs")
    i = (2164, 2168, 2292).index(rows)
    if observed != (INPUT[i], WEIGHT[rank], STOCK[rank][i]):
        raise ValueError("QKVZ operand, loaded shard or complete stock output mismatch")
    return "bypass" if wave == 3 else arm["mode"]


def fingerprint(t):
    import torch

    return sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def compute(packed, weight, start):
    import torch
    from bf16_experimental_backend import PreparedProjection
    from qwen_r9700_lab.bf16_backend_contract import CertifiedArithmetic, Descriptor

    rows = packed.shape[0]
    sizes = {min(512, rows - i) for i in range(0, rows, 512)}
    descs = {
        n: Descriptor(
            CertifiedArithmetic.STAGED, 6144, 2048, fallback_capacity=n * 6144 // 8
        )
        for n in sizes
    }
    planned = sum(d.workspace_bytes(n) for n, d in descs.items())
    if planned > 256 * 1024**2:
        raise ValueError("QKVZ stage exceeds screened workspace cap")
    plans = {n: PreparedProjection(d, weight, n) for n, d in descs.items()}
    out = torch.empty((2164, 6144), device=packed.device, dtype=packed.dtype)
    for offset in range(0, rows, 512):
        end = min(rows, offset + 512)
        tile = plans[end - offset].run(packed[offset:end])
        if not torch.isfinite(tile).all().item():
            raise ValueError("QKVZ certified tile rejected")
        first = max(offset, start)
        out[first - start : end - start].copy_(tile[first - offset :])
    return out, planned


def apply(prefix, packed, native, weight, scope, wave):
    global _seen, _sealed_arm
    if scope is None or scope[-1] != 2 or not prefix.endswith(".layers.2.linear_attn"):
        return
    root, rows, _, _, start, _ = scope
    flag = root / MARKER
    if not flag.exists():
        return
    import torch

    if flag.is_symlink() or not flag.is_file() or flag.stat().st_size > 1024:
        raise ValueError("invalid QKVZ gate")
    if (
        wave != _seen
        or torch.cuda.is_current_stream_capturing()
        or torch.distributed.get_world_size() != 2
        or any(
            not t.is_cuda
            or t.device != native.device
            or t.dtype != torch.bfloat16
            or not t.is_contiguous()
            for t in (packed, native, weight)
        )
        or tuple(packed.shape) != (rows, 2048)
        or tuple(native.shape) != (rows, 6144)
        or tuple(weight.shape) != (6144, 2048)
        or rows not in ROWS
    ):
        raise ValueError("unexpected QKVZ device, shape, stride or chronology")
    rank = torch.distributed.get_rank()
    marker_bytes = flag.read_bytes()
    if _sealed_arm is not None and marker_bytes != _sealed_arm:
        raise ValueError("QKVZ arm changed within the six waves")
    arm = json.loads(marker_bytes)
    observed = tuple(fingerprint(t) for t in (packed, weight, native))
    mode = admit(arm, rank, wave, rows, start, observed, time.time())
    peer = fingerprint(native[:start])
    canonical = None
    planned = 0
    if mode != "bypass":
        result, planned = compute(packed, weight, start)
        canonical = fingerprint(result)
        if canonical != CANONICAL[rank]:
            raise ValueError(
                "QKVZ candidate differs from independent full-word CPU oracle"
            )
        admit(arm, rank, wave, rows, start, observed, time.time())
        if mode == "apply":
            native[start:].copy_(result)
    post = fingerprint(native)
    if (
        fingerprint(native[:start]) != peer
        or (mode != "apply" and post != observed[2])
        or (mode == "apply" and fingerprint(native[start:]) != canonical)
    ):
        raise ValueError("QKVZ no-op, bypass, or peer custody failed")
    evidence = dict(
        rank=rank,
        wave=wave,
        rows=rows,
        start=start,
        mode=mode,
        input_sha256=observed[0],
        weight_sha256=observed[1],
        stock_sha256=observed[2],
        canonical_focal_sha256=canonical,
        post_sha256=post,
        peer_sha256=peer,
        workspace_bytes=planned,
    )
    with (root / f"dense-qkvz-substitution-rank{rank}-wave{wave}.json").open(
        "x"
    ) as stream:
        json.dump(evidence, stream)
    _sealed_arm = marker_bytes
    _seen += 1
