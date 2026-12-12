"""Stage a target-only, position-15 convolution substitution on the authenticated serial worker."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from prepare_qwen38_position15_window import prepare, checksum
from stage_qwen38_pos15_raw import once

SOURCE = "08737a70ec2fbd57d0a8802982a0931ebe11951d5da14447de9a84f8694ab187"
CONTRACT = "qwen38-pos15-conv-target-contract.json"


def stage(dest):
    dest = dest.resolve()
    prepare("control", dest)
    model = dest / "target/qwen_gdn_linear_attn.py"
    if checksum(model) != SOURCE:
        raise ValueError("qualified target source drift")
    source = model.read_text()
    start = source.index('gdn_states(self.prefix,"native_serial"')
    end = source.index(
        '        gdn_rows(self.prefix,"convolution",mixed_qkv_non_spec)', start
    )
    region = source[start:end]
    pre = """        pos15 = (frame is not None and frame["positions"] == [15] and layer == 0)
        apply_pos15 = False
        if pos15:
            from pathlib import Path
            from ie026_native_trace import digest
            from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

            rank = get_tensor_model_parallel_rank()
            if (get_tensor_model_parallel_world_size() != 2 or self.tp_size != 2
                    or rank not in (0, 1) or self.tp_rank != rank
                    or frame["indices"] != [0] or tuple(mixed_qkv.shape) != (1, 5120)
                    or num_actual_tokens != 1 or conv_state.shape[-1] != 3):
                raise ValueError("wrong active target rank, descriptor or focal row")
            ref = CONTRACT_DATA
            expected = ref["control"][rank]
            history = frame["rows"]["convolution_operands"]
            if (digest(mixed_qkv[0]) != expected["current"]
                    or [v[0] for v in history] != [expected[k] for k in ("history", "weight", "bias")]):
                raise ValueError("target convolution input changed")
            apply_pos15 = Path("/ie026-capture/pos15-target-apply").exists()
        if apply_pair or apply_pos15:
"""
    data = json.loads(Path(__file__).with_name(CONTRACT).read_text())
    region = once(
        region, "        if apply_pair:\n", pre.replace("CONTRACT_DATA", repr(data))
    )
    region = once(
        region,
        '            frame["states"]["single_row_r4d_applied"] = True',
        '            if apply_pair:\n                frame["states"]["single_row_r4d_applied"] = True',
    )
    post = """        if pos15:
            actual = digest(mixed_qkv_non_spec[0])
            if actual != ref["mtp" if apply_pos15 else "control"][rank]["native_qkv"]:
                raise ValueError("live target convolution missed the independent native oracle")
            frame["states"]["position15_convolution"] = dict(rank=rank, apply=apply_pos15, output=actual)
"""
    model.write_text(source[:start] + region + post + source[end:])
    compile(model.read_text(), str(model), "exec")
    runner = dest / "run.sh"
    gate = dest / "gate/check_qwen38_pos15_target.py"
    shutil.copyfile(Path(__file__).with_name(gate.name), gate)
    runner.write_text(
        once(
            runner.read_text(),
            '"$r/gate/check_qwen38_position15_wire.py"',
            '"$r/gate/check_qwen38_pos15_target.py"',
        )
    )
    manifest = dest / "target/inputs.sha256"
    paths = [Path(line.split("  ", 1)[1]) for line in manifest.read_text().splitlines()]
    if model not in paths or runner not in paths:
        raise ValueError("target runtime or runner omitted from custody")
    manifest.write_text(
        "".join(f"{checksum(p)}  {p}\n" for p in sorted([*paths, gate]))
    )
    subprocess.run(["sha256sum", "--check", "--quiet", manifest], check=True)
    subprocess.run(["bash", "-n", runner], check=True)
    return checksum(manifest), checksum(model)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    print(stage(p.parse_args().dest))
