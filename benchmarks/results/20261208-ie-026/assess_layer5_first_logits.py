"""Check private first-logit rows and preserve probe-off response fidelity."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from ie026_layer5_first_logits import HIDDEN_WIDTH, PROMPT_END, VOCABULARY, WAVES


def private_bytes(path, limit):
    stat = path.stat()
    if path.is_symlink() or stat.st_mode & 0o077 or not 0 < stat.st_size <= limit:
        raise ValueError(f"invalid private score file: {path.name}")
    return path.read_bytes()


def load(run, probe_off):
    probes = run / "first-logits"
    result, prompts = {}, {}
    for wave in sorted(WAVES):
        arm, index = wave.rsplit("-", 1)
        relative = Path(arm) / f"{index}.json"
        payload = json.loads((run / relative).read_bytes())
        if payload != json.loads((probe_off / relative).read_bytes()):
            raise ValueError(f"logit probe affected returned response at {wave}")
        roles = ("focal",) if arm == "solo" else ("focal", "peer")
        if set(roles) != payload.keys():
            raise ValueError("unexpected serving response roles")
        for role in roles:
            for rank in (0, 1):
                stem = f"{wave}-{role}-rank{rank}"
                receipt = json.loads(private_bytes(probes / f"{stem}.json", 8192))
                prompt = payload[role]["prompt_token_ids"]
                prompts[(wave, role)] = prompt
                if (len(prompt) != PROMPT_END[role] + 1 or
                    (receipt["wave"], receipt["role"], receipt["rank"],
                     receipt["position"], receipt["consumed"]) !=
                    (wave, role, rank, len(prompt) - 1, prompt[-1])):
                    raise ValueError(f"score row has unexpected request ownership: {stem}")
                surfaces = receipt["surfaces"]
                if surfaces.keys() != ({"head", "logits"} if rank == 0 else {"head"}):
                    raise ValueError("incomplete rank score surfaces")
                for name, surface in surfaces.items():
                    filename = f"{stem}-{name}.raw"
                    if surface["file"] != filename:
                        raise ValueError("unexpected score file name")
                    data = private_bytes(probes / filename, 2 * 1024**2)
                    width = {"torch.bfloat16": 2, "torch.float32": 4}[surface["dtype"]]
                    expected_words = VOCABULARY if name == "logits" else HIDDEN_WIDTH
                    if (surface["words"] != expected_words or expected_words * width != len(data)
                            or sha256(data).hexdigest() != surface["sha256"]):
                        raise ValueError("private score file crossed its sealed descriptor")
                    result[(wave, role, rank, name)] = surface
    if len(list(probes.glob("*.raw"))) != len(result):
        raise ValueError("unexpected extra score rows")
    return result, prompts


def compare(left, right):
    result = []
    for (wave, role, rank, surface), a in left.items():
        b = right[(wave, role, rank, surface)]
        if (a["dtype"], a["words"]) != (b["dtype"], b["words"]):
            raise ValueError("compared score descriptors differ")
        result.append(dict(wave=wave, role=role, rank=rank, surface=surface,
                           dtype=a["dtype"], words=a["words"],
                           left_sha256=a["sha256"], right_sha256=b["sha256"],
                           exact=a["sha256"] == b["sha256"]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("noop", "noop_off", "candidate", "candidate_off"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    noop, noop_prompts = load(args.noop, args.noop_off)
    candidate, candidate_prompts = load(args.candidate, args.candidate_off)
    if noop_prompts != candidate_prompts:
        raise ValueError("frozen prompt panel changed between serving modes")
    result = {"probe_off_wires_exact": True, "position_scope": "first-completion",
              "scores": compare(noop, candidate), "grouped_focal_vs_solo": {}}
    for mode, scores in (("noop", noop), ("candidate", candidate)):
        grouped = {key: score for key, score in scores.items()
                   if key[0].startswith("grouped-") and key[1] == "focal"}
        if any(noop_prompts[(wave, role)] != noop_prompts[("solo-0", role)]
               for wave, role, _, _ in grouped):
            raise ValueError("grouped focal prompt differs from solo reference")
        solo = {key: scores[("solo-0", *key[1:])] for key in grouped}
        result["grouped_focal_vs_solo"][mode] = compare(solo, grouped)
    print(json.dumps(result, indent=2))
