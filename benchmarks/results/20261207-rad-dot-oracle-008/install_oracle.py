"""Extend the checkpoint-backed replay with one owner-bound causal substitution."""
from pathlib import Path
import sys


def replace(path, anchor, new):
    source = path.read_text()
    if source.count(anchor) != 1:
        raise ValueError(f"ambiguous anchor: {path}: {anchor}")
    source = source.replace(anchor, new, 1)
    compile(source, str(path), "exec")
    path.write_text(source)


root = Path(sys.argv[1])
path = root / "replay_gemm.py"
replace(path, '    expected_rows = {"solo-trace": 1, "mixed-trace": 1418}[label]',
        '''    baseline = "solo-trace" if label == "solo-trace" else "mixed-trace"
    expected_rows = {"solo-trace": 1, "mixed-trace": 1418}[baseline]''')
replace(path, 'if (x := json.loads(line))["label"] == label}',
        'if (x := json.loads(line))["label"] == baseline}')
replace(path, '{label}-rank{rank}-{key}.bin', '{baseline}-rank{rank}-{key}.bin')
replace(path, '    with (ROOT / f"{label}-replay-rank{rank}.json").open("x") as stream:',
        '''    oracle = "3b376da649f3b802e563f2715a77d89d2bca00e38d3affac878405b3a98753d1"
    if not observed["native_match"] or digest(solo) != oracle or row != 0:
        raise ValueError("one-row oracle or native replay custody failed")
    context.radiance_oracle_downstream = event
    output = native_lowrank
    if label in ("mixed-noop-trace", "mixed-oracle-trace"):
        replacement = solo if label == "mixed-oracle-trace" else native
        output = native_lowrank.clone()
        output[row].copy_(replacement.to(output.device))
        if not torch.equal(output[1:], native_lowrank[1:]):
            raise ValueError("a nonfocal row changed")
    observed.update(output_sha256=digest(output[row]), intervention=label)
    with (ROOT / f"{label}-replay-rank{rank}.json").open("x") as stream:''')
with path.open("a") as stream:
    stream.write('''    return output


def downstream(layer, stage, value):
    import torch
    from vllm.forward_context import get_forward_context

    event = getattr(get_forward_context(), "radiance_oracle_downstream", None)
    if event is None:
        return
    label, owner, row, position, token = event
    rank = torch.distributed.get_rank()
    with (ROOT / f"downstream-rank{rank}.jsonl").open("a") as stream:
        print(json.dumps(dict(label=label, position=position, owner=owner, token=token,
                              layer=layer, boundary=stage, sha256=digest(value[row]))),
              file=stream)
''')
compile(path.read_text(), str(path), "exec")
replace(root / "hyperconnection.py",
        '        replay(self, replay_residual, prev_block_output, prev_injection,\n               xn, lowrank, hc_combine_norm)',
        '''        replayed = replay(self, replay_residual, prev_block_output, prev_injection,
                          xn, lowrank, hc_combine_norm)
        if replayed is not None:
            lowrank = replayed''')
replace(root / "model.py",
        'def _phase2_width_layer_capture(layer, stage, value, positions, input_ids):',
        '''def _phase2_width_layer_capture(layer, stage, value, positions, input_ids):
    if layer.layer_idx >= 3:
        from replay_gemm import downstream
        downstream(layer.layer_idx, stage, value)''')
