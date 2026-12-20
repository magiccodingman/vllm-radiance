"""Admit the shared-down apply arm only after its no-op reproduces the frozen run."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from assess_dense_layer2_moe_capture import BASELINE, digest, require
from assess_native_layer2_routes import assess as assess_routes
from dense_layer2_shared_reference import CERT_SHA, ROWS, SITE
from replay_dense_qkvz_frames import raw_frame


def check_same_observations(current, historical):
    streams = sorted(historical.glob("*.jsonl"))
    manifest = "".join(f"{p.name} {digest(p)}\n" for p in streams)
    require(len(streams) == 54 and sha256(manifest.encode()).hexdigest() == BASELINE,
            "historical stream seal differs")
    require(sorted(p.name for p in current.glob("*.jsonl")) == [p.name for p in streams],
            "no-op stream inventory differs")
    for p in streams:
        require(digest(current / p.name) == digest(p), f"stream differs: {p.name}")


def assess(run, baseline, certificate):
    require(run.resolve() != baseline.resolve(), "self-comparison")
    require(digest(certificate) == CERT_SHA, "incorrect shared-down certificate")
    plan = json.loads(certificate.read_bytes())["sites"][SITE]
    obs, prior = run / "observations", baseline / "observations"
    check_same_observations(obs, prior)
    for wave in range(6):
        relative = Path("solo" if wave < 3 else "grouped") / f"{wave % 3}.json"
        require(digest(run / relative) == digest(baseline / relative), f"wire changed: {wave}")
    old_routes = json.loads((baseline / "native-route-report.json").read_bytes())
    new_routes = assess_routes(run, certificate, CERT_SHA)
    require(json.dumps(new_routes["all_rank_frame_digests"]) == json.dumps(old_routes["all_rank_frame_digests"]),
            "native expert IDs or normalized weights changed")

    names = {f"shared-down-consumer-rank{r}-wave{w}.json" for r in range(2) for w in range(6)}
    require({p.name for p in obs.glob("shared-down-consumer-*.json")} == names,
            "consumer receipt inventory differs")
    for rank in range(2):
        seen = []
        for wave, rows in enumerate(ROWS):
            start = rows - 2164
            ref = plan[str(rank)]
            prefix = f"dense-layer2-{SITE}-rank{rank}"
            raw_receipt = json.loads((obs / f"{prefix}-wave{wave}.json").read_bytes())
            frame = raw_frame(obs, raw_receipt["output"], f"{prefix}-case{wave}-output.raw", rows, 2048)
            require(raw_receipt["output"]["sha256"] == ref["packed"][wave][1],
                    "retained stock shared-down output differs from certificate")
            with frame.open("rb") as stream:
                peer = sha256(stream.read(start * 2048 * 2)).hexdigest()
                focal = sha256(stream.read()).hexdigest()
            cell = json.loads((obs / f"shared-down-consumer-rank{rank}-wave{wave}.json").read_bytes())
            require((cell["rank"], cell["case"], cell["rows"], cell["start"], cell["mode"])
                    == (rank, wave, rows, start, "noop")
                    and cell["apply"] is False and cell["stock"] == cell["consumed"] == ref["packed"][wave][1]
                    and cell["expected_peer"] == peer and cell["expected_focal"] == focal,
                    "actual no-op gate input differs from certified native input")
            seen.append(tuple(bytes.fromhex(cell[k]) for k in ("gated_full", "gated_focal", "gated_peer")))
            require(all(len(value) == 32 for value in seen[-1]), "invalid gated digest")
        require(seen[0] == seen[1] == seen[2] and seen[4] == seen[5], "post-gate repeat drift")
    smoke = json.loads((run / "restored-stream.json").read_bytes())
    require((run / "exit-status.txt").read_text().strip() == "0"
            and not (run / "watchdog-stop").exists()
            and smoke["done"] is True and smoke["finish_events"] == 1 and smoke["content_chunks"] >= 1,
            "run did not exit and restore cleanly")
    return {"run": run.name, "streams": 54, "wires": 6, "consumers": 12,
            "routes_exact": True, "restored_stream": smoke}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "baseline", "certificate"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.run, args.baseline, args.certificate), indent=2))
