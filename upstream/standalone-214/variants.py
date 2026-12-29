"""Additional offline fixtures for the 2.14 screen. No live config is read."""

from pathlib import Path
import math
import struct
import sys
import yaml


def vector(path):
    # Shape only. No learned behavior, personal data or weights.
    def pack(fmt, *values):
        return struct.pack("<" + fmt, *values)

    def string(s):
        return pack("Q", len(s)) + s.encode("ascii")

    n, width = 51, 6656
    data = b"GGUF" + pack("IQQ", 3, n, 3)
    for k, v in (
        ("general.architecture", "controlvector"),
        ("controlvector.model_hint", "museglimmer"),
    ):
        data += string(k) + pack("I", 8) + string(v)
    data += string("controlvector.layer_count") + pack("Ii", 5, n)
    for i in range(n):
        data += string(f"direction.{i + 1}") + pack("IQIQ", 1, width, 0, i * width * 4)
    with path.open("xb") as f:
        f.write(data + bytes(-len(data) % 32))
        for i in range(n):
            row = [math.sin(0.001 * (i + 2) * j + 0.1 * (i + 1)) for j in range(width)]
            norm = math.sqrt(sum(x * x for x in row))
            f.write(pack(f"{width}f", *(x / norm for x in row)))


def generate(folder):
    vector(folder / "synthetic.gguf")
    for tp in (1, 2):

        def write(name, fleet=False, **updates):
            cfg = yaml.safe_load(
                (folder / f"muse-int4-efficient-tp{tp}-auto.yaml").read_text()
            )
            settings = cfg["models"]["muse15"]
            for k, v in updates.items():
                k = k.replace("_", "-")
                if v is None:
                    settings.pop(k, None)
                else:
                    settings[k] = v
            if fleet:
                settings.update(flex=True, preload=True)
                cfg["models"]["trial535"] = dict(
                    settings, model="/models/trial535.rad", preload=False
                )
                cfg["scheduler"] = {
                    "max-in-flight": 4,
                    "warm-up": True,
                    "load-timeout": "300s",
                }
            with (folder / f"tp{tp}-{name}.yaml").open("x") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)

        write(
            "adaptive", draft_depth="adaptive", draft_verify=None, draft_coupling=None
        )
        write("hybrid", draft_hybrid="on")
        write("target", num_speculative_tokens=0)
        if tp == 1:
            # Diagnostic replay only. This queues otherwise concurrent requests.
            write("serial", max_num_seqs=1)
            write("ck4", checkpoint_interval=4096)
        write(
            "context",
            max_model_len=262144,
            max_num_seqs=4,
            checkpoint_policy="tip-only",
            kv_streaming="off",
            prefix_cache_mib=1024,
            checkpoint_slots=8,
        )
        write("vector", control_vector_file="/settings/synthetic.gguf")
        write("queue64", max_num_seqs=64, max_model_len=16384)
        write("limit", draft_max_lanes=23)
        for mode in ("auto", "ram", "vram", "disk", "small"):
            opts = {"image_tokens": 256} if mode == "small" else {}
            if mode not in ("auto", "small"):
                opts["vision_tower_placement"] = mode
            for fleet in (False, True):
                write(
                    ("fleet-" if fleet else "vision-") + mode,
                    fleet=fleet,
                    max_model_len=262144,
                    max_num_seqs=4,
                    mm_max_patches=4096,
                    checkpoint_policy="tip-only",
                    kv_streaming="off",
                    prefix_cache_mib=1024,
                    checkpoint_slots=8,
                    **opts,
                )


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
