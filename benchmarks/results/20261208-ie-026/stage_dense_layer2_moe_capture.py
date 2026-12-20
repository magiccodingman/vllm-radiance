"""Install passive captures on two existing layer-two projection hooks."""
from hashlib import sha256
from pathlib import Path
import sys


def stage(source):
    if sha256(source).hexdigest()!="9e98beb89fc722ff7f4d839b84a1e0bff229d548ae7ed89d4cca53c86e216248":
        raise ValueError("wrong observer source")
    text=source.decode()
    anchor="                tap(stage, linear)\n                if substitute:"
    if text.count(anchor)!=1:
        raise ValueError("ambiguous native MoE hook")
    text=text.replace(anchor,'''                if (layer == 2 and stage in ("router","shared-down_proj")
                        and (root/"dense-layer2-moe-pair-operands-enabled").is_file()):
                    if capture or intervene:
                        raise ValueError("combined capture requires stock linear and separate raw custody")
                    from dense_layer2_moe_capture import capture as retain_pair
                    inputs = args[:1] or tuple(x for x in kwargs.values() if torch.is_tensor(x))
                    native_input, = inputs
                    retain_pair(root,case,stage,rank,rows,start,native_input,linear,module.weight)
'''+anchor)
    compile(text,"ie026_qwen4_prefill_boundary.py","exec")
    return text


if __name__=="__main__":
    output=stage(Path(sys.argv[1]).read_bytes())
    with Path(sys.argv[2]).open("x") as out:
        out.write(output)
