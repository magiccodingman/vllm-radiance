from pathlib import Path
import hashlib
import json
import os
import shutil
import sys

old, new = map(Path, sys.argv[1:3])
dictionary = len(sys.argv) == 4 and sys.argv[3] in {"--stock-dictionary", "--stock-dictionary-frontier"}
certificate = Path(sys.argv[3]) if len(sys.argv) == 4 and not dictionary else None
owner = new.stat().st_uid, new.stat().st_gid
records = []
for line in (old / "target/inputs.sha256").read_text().splitlines():
    source = Path(line.split("  ", 1)[1])
    destination = new / source.relative_to(old)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    os.chown(destination, source.stat().st_uid, source.stat().st_gid)
    records.append(destination)

def edit(relative, old_text, new_text):
    path = new / relative
    source = path.read_text()
    if source.count(old_text) != 1:
        raise ValueError(f"unexpected anchor in {relative}: {old_text!r}")
    updated = source.replace(old_text, new_text)
    if path.suffix == ".py":
        compile(updated, str(path), "exec")
    path.write_text(updated)

for relative in ("run.sh", "target/launch.sh"):
    path = new / relative
    path.write_text(path.read_text().replace(old.name, new.name))

if dictionary:
    path = "gate/radiance_grouped_observer.py"
    edit(path, "slots = {3: (0, 4), 6: (1, 8), 10: (0, 8)}",
         "slots = {1: (0, 4), 7: (0, 8), 11: (1, 8), 15: (0, 4)}")
    edit(path, "!= [45, 46, 47, 48]", "!= [46, 47, 48, 49]")
    edit(path, '_ACTIVE_PACKET["step"] in (3, 6, 10)',
         '_ACTIVE_PACKET["step"] in (1, 7, 11, 15)')
    if sys.argv[3] == "--stock-dictionary-frontier":
        edit(path, 'slot is not None and site.endswith(".block") and site.startswith("exit.")',
             'slot is not None and ((site.endswith(".block") and site.startswith("exit."))'
             ' or site.startswith("successor.layer0."))')
elif certificate is None:
    path = "gate/radiance_grouped_observer.py"
    anchor = "def captures_final_mixer_boundary():\n    directory = _observer_directory()"
    edit(path, anchor, anchor + """
    if directory and (Path(directory) / "target-heldout-event").is_file():
        return _heldout_event_slot(Path(directory), _ACTIVE_PACKET) is not None""")
    edit(path, 'or site.startswith(("layer7.", "qsa7.", "successor.layer7.",',
         'or site.startswith(("final.", "lm-head.", "layer7.", "qsa7.", "successor.layer7.",')
    anchor = '    marker = root / "target-verifier-successor-final-trace"\n    if marker.is_file() and _SUCCESSOR_PACKET is not None and ('
    edit(path, anchor, '''    if (root / "target-heldout-event").is_file():
        slot = _heldout_event_slot(root, packet)
        if slot is None:
            return processor(head, hidden)
        if (packet["query_starts"] != packet["logit_offsets"]
                or hidden.shape != (packet["real_rows"], 2048)):
            raise ValueError("held-out head row selection changed")
        token = _TARGET_LM_HEAD.set(True)
        try:
            return processor(head, hidden)
        finally:
            _TARGET_LM_HEAD.reset(token)
''' + anchor)
    edit(path, "def observe_local_target_logits(hidden, logits, weight):",
         "_HELDOUT_HEAD_WEIGHT_SHA256 = None\n\n\ndef observe_local_target_logits(hidden, logits, weight):")
    anchor = '    directory = Path(_observer_directory())\n    marker = directory / "target-verifier-successor-final-trace"'
    edit(path, anchor, '''    directory = Path(_observer_directory())
    if (directory / "target-heldout-event").is_file():
        global _HELDOUT_HEAD_WEIGHT_SHA256
        import torch

        packet = _ACTIVE_PACKET
        slot = _heldout_event_slot(directory, packet)
        start, stop = packet["query_starts"][slot:slot + 2]
        if (logits.shape != (packet["real_rows"], 124160)
                or weight.shape != (124160, 2048)
                or hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
                or logits.dtype not in (torch.bfloat16, torch.float32)):
            raise ValueError("held-out stock head descriptor changed")
        if _HELDOUT_HEAD_WEIGHT_SHA256 is None:
            weight_digest = hashlib.sha256()
            for chunk in weight.detach().split(1024):
                weight_digest.update(chunk.cpu().contiguous().view(torch.uint8).numpy())
            _HELDOUT_HEAD_WEIGHT_SHA256 = weight_digest.hexdigest()
        observe_target_layer("lm-head.hidden", hidden)
        observe_target_layer("lm-head.local", logits)
        payload = {"hidden": hidden[start:stop].detach().cpu().contiguous(),
                   "local": logits[start:stop].detach().cpu().contiguous(),
                   "weight_sha256": _HELDOUT_HEAD_WEIGHT_SHA256}
        step, rank = packet["step"], packet["rank"]
        with open(directory / f"heldout-lm-head-rank-{rank}-step-{step:03}.pt",
                  "xb", opener=_open_private_capture) as stream:
            torch.save(payload, stream)
        return logits
    marker = directory / "target-verifier-successor-final-trace"''')
else:
    path = "gate/radiance_grouped_observer.py"
    anchor = '''            torch.save(payload, stream)
        return logits
    marker = directory / "target-verifier-successor-final-trace"'''
    edit(path, anchor, '''            torch.save(payload, stream)
        from successor_gdn_staged_holdout import digest
        from successor_vocabulary_staged import project_focal

        raw = (directory / "heldout-vocabulary-reference.seal").read_bytes()
        seal = (directory / "target-heldout-vocabulary-apply").read_text().strip()
        if len(raw) > 8192 or hashlib.sha256(raw).hexdigest() != seal:
            raise ValueError("held-out vocabulary reference failed authentication")
        cell = json.loads(raw)[str(rank)]
        focal = hidden[start:stop]
        if (digest(focal) != cell["input_sha256"]
                or _HELDOUT_HEAD_WEIGHT_SHA256 != cell["weight_sha256"]
                or digest(logits[start:stop]) != cell["stock_by_step"][str(step)]):
            raise ValueError("held-out vocabulary operands or stock output diverged")
        exact, timing = project_focal(focal, weight)
        if logits.dtype != exact.dtype or digest(exact) != cell["reference_sha256"]:
            raise ValueError("live held-out vocabulary result diverged from independent reference")
        updated = logits.clone()
        updated[start:stop].copy_(exact)
        if not torch.equal(updated[:start], logits[:start]) or not torch.equal(updated[stop:], logits[stop:]):
            raise ValueError("held-out vocabulary substitution changed peer rows")
        receipt = dict(rank=rank, step=step, slot=slot, rows=packet["real_rows"],
                       output_sha256=digest(exact), peers_exact=True, **timing)
        with (directory / f"heldout-vocabulary-apply-rank-{rank}-step-{step:03}.json").open("x") as stream:
            json.dump(receipt, stream)
        return updated
    marker = directory / "target-verifier-successor-final-trace"''')
    edit("gate/run_resident_panels.py", '"heldout-shared-family-weights.seal"}',
         '"heldout-shared-family-weights.seal", "heldout-vocabulary-reference.seal", "target-heldout-vocabulary-apply"}')
    report = json.loads(certificate.read_text())
    cells = {}
    for rank, arm in report["ranks"].items():
        arithmetic = arm["head_arithmetic"]
        cells[rank] = {key: arithmetic[key] for key in ("input_sha256", "weight_sha256", "reference_sha256")}
        cells[rank]["stock_by_step"] = {str(frame["step"]): frame["stock_sha256"] for frame in arithmetic["frames"]}
    directory = new / "observer/panel-1"
    payload = json.dumps(cells, sort_keys=True).encode()
    reference = directory / "heldout-vocabulary-reference.seal"
    reference.write_bytes(payload)
    seal = directory / "target-heldout-vocabulary-apply"
    seal.write_text(hashlib.sha256(payload).hexdigest() + "\n")
    records.extend((reference, seal))
for relative in ("capture", "admission", "reference"):
    (new / relative).mkdir(exist_ok=True)
(new / "artifacts").symlink_to((old / "artifacts").resolve(strict=True))
for folder, dirs, _ in os.walk(new, followlinks=False):
    for name in dirs:
        directory = Path(folder) / name
        if not directory.is_symlink():
            os.chown(directory, *owner)
with (new / "target/inputs.sha256").open("x") as stream:
    for item in records:
        with item.open("rb") as payload:
            print(f'{hashlib.file_digest(payload, "sha256").hexdigest()}  {item}', file=stream)
