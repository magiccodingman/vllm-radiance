"""Add passive full-packed capture to the pinned layer-two MLP native HC-up hook."""
from hashlib import sha256
from pathlib import Path
import sys


def stage(source):
    if sha256(source).hexdigest() != "d920ff8b92c3e325c5693772169d695fa2451a9165853f4c2d8dd96f650d0911":
        raise ValueError("unexpected layer-two HC-up source")
    anchor = '            if mlp_history_layer == 2 and history_site == "attention":'
    text = source.decode()
    if text.count(anchor) != 1:
        raise ValueError("ambiguous HC-up boundary")
    text = text.replace(anchor,'''            if mlp_history_layer == 2 and history_site == "mlp":
                from dense_layer2_mlp_operands import capture
                capture(lowrank, gate, self.input_mix_weight_up.weight, mlp_history_positions)
''' + anchor)
    compile(text,"hyperconnection.py","exec")
    return text


if __name__ == "__main__":
    text = stage(Path(sys.argv[1]).read_bytes())
    with Path(sys.argv[2]).open("x") as f:
        f.write(text)
