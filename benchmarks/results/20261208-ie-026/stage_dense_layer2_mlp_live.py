"""Stage producer and actual gate-mix consumer around the captured layer-two MLP HC-up hook."""
from hashlib import sha256
from pathlib import Path
import sys


def stage(source):
    if sha256(source).hexdigest()!="f24c5be153e0ea7af3e822812fb4e9bdb403763ece6ba78bcc4993f6d9285008":
        raise ValueError("capture hook identity differs")
    text=source.decode()
    anchor="                capture(lowrank, gate, self.input_mix_weight_up.weight, mlp_history_positions)"
    call="        block_input = hc_gate_mix(xn, gate, self.hc_count)"
    before, unique, after = text.partition(anchor)
    if not unique or anchor in after or after.count(call)!=1:
        raise ValueError("ambiguous MLP HC-up capture/consumer")
    after=after.replace(call,'''        if mlp_history_positions is not None and mlp_history_layer == 2 and history_site == "mlp":
            from dense_layer2_mlp_live import consume
            block_input = consume(hc_gate_mix, xn, gate, self.hc_count, mlp_history_positions)
        else:
            block_input = hc_gate_mix(xn, gate, self.hc_count)''')
    text=before+unique+'''
                from dense_layer2_mlp_live import intervene
                intervene(lowrank, gate, self.input_mix_weight_up.weight, mlp_history_positions)'''+after
    compile(text,"hyperconnection.py","exec")
    return text


if __name__=="__main__":
    output=stage(Path(sys.argv[1]).read_bytes())
    with Path(sys.argv[2]).open("x") as stream:
        stream.write(output)
