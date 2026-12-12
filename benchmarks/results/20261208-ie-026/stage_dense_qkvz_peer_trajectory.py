"""Instrument the two established model boundaries on the pinned peer-only fixture."""
from hashlib import sha256
from pathlib import Path
import sys


def stage(source):
    if sha256(source).hexdigest() != "09036267ee7e4648256b1a5b8a3fa6a08662746bb2b8e39aceeed8989dd10429":
        raise ValueError("peer trace requires the frozen Qwen4 source")
    text = source.decode()
    for stage_name, tensor in (("entry","hidden_states"), ("attention-input","block_input")):
        original = f'        observe(self.layer_idx, "{stage_name}", {tensor}, positions, self.use_hc_sequence_parallel)\n'
        if text.count(original) != 1:
            raise ValueError("peer trace seam is ambiguous")
        layer = 0 if stage_name == "entry" else 2
        addition = (f'        if self.layer_idx == {layer}:\n'
                    '            from dense_qkvz_peer_trajectory import capture\n'
                    f'            capture(self.layer_idx, "{stage_name}", {tensor}, positions, input_ids, self.use_hc_sequence_parallel)\n')
        text = text.replace(original, original + addition)
    compile(text, "model.py", "exec")
    return text


if __name__ == "__main__":
    with Path(sys.argv[2]).open("x") as out:
        out.write(stage(Path(sys.argv[1]).read_bytes()))
