import hashlib
import json
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
pins_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_name("pins.json")
pins = json.loads(pins_path.read_text())
for big in (False, True):
    for m in pins:
        fmt = m["id"]
        dst = root / (m["id"].split("/")[1] + "-" + m["sha"][:8])
        dst.mkdir(exist_ok=True)
        for item in m["siblings"]:
            fn = item["rfilename"]
            if Path(fn).name != fn or fn in (".", ".."):
                raise ValueError(fn)
            if (item["size"] > 5000000) != big:
                continue
            p = dst / fn
            tmp = p.with_suffix(p.suffix + ".part")
            if not p.exists():
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "4",
                        "--connect-timeout",
                        "15",
                        "--speed-limit",
                        "2048",
                        "--speed-time",
                        "60",
                        "-C",
                        "-",
                        "-o",
                        str(tmp),
                        "https://huggingface.co/"
                        + m["id"]
                        + "/resolve/"
                        + m["sha"]
                        + "/"
                        + fn,
                    ],
                    check=True,
                )
            f = p if p.exists() else tmp
            if f.stat().st_size != item["size"]:
                raise ValueError(fn)
            if "lfs" in item:
                with f.open("rb") as stream:
                    if (
                        hashlib.file_digest(stream, "sha256").hexdigest()
                        != item["lfs"]["sha256"]
                    ):
                        raise ValueError(fn)
            else:
                if (
                    hashlib.sha1(
                        b"blob " + str(item["size"]).encode() + b"\0" + f.read_bytes()
                    ).hexdigest()
                    != item["blobId"]
                ):
                    raise ValueError(fn)
            if f != p:
                f.rename(p)
            print(fmt, fn, flush=True)
        if big:
            (dst / "REVISION").write_text(m["sha"] + "\n")
