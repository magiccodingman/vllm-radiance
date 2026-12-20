"""Experimental R56 derivative, two complete prompt owners only."""
from pathlib import Path
from hashlib import sha256

import sysconfig

ROOT = Path(sysconfig.get_path("purelib")) / "vllm"
FILES = {
    "mixed": ("radiance_mixed4.py", "4d7e35729f3acb6ee58c19ff057a5aed2783dc926eae553ca6cdcf0da27935b9"),
    "qsa": ("models/qwen4_exp/amd/qsa.py", "0e992e0c05a59813da48ff0bf1967fa8a11e57a325386f31c39bc2f10ccbeb60"),
    "norm": ("model_executor/layers/layernorm.py", "84a00c3025bac380095e0c8227012e6158f3a3af925fb496cd66d5df030fbe00"),
    "utils": ("model_executor/layers/utils.py", "f59f4a05ce18d3697b397c2fe295530d3e14c107fbbe5da8c4793cff9de597ae"),
}

def write(name, src):
    rel, pin = FILES[name]
    if sha256(src.encode()).hexdigest() != pin:
        raise ValueError(f"unexpected joint candidate: {rel}")
    compile(src, rel, "exec")
    (ROOT / rel).write_text(src)

def patch(name,pin,anchor,change):
    src=(ROOT / FILES[name][0]).read_text()
    assert sha256(src.encode()).hexdigest()==pin and src.count(anchor)==1
    src=src.replace(anchor,change)
    compile(src,name+".py","exec")
    write(name, src)

point="    token = _rows.set(pair)"
patch("mixed","fa7de2c30114dfb28970b0cf2160b6f82dfa8edf7815c48b0abef2728876e369",point,'''    elif (_ENABLED and mode == "NONE" and batch.num_reqs == batch.num_reqs_after_padding == 2
          and batch.num_tokens == batch.num_tokens_after_padding
          and list(batch.is_prefilling_np) == [True, True]
          and list(batch.cu_num_logits_np) == [0, 1, 2]
          and len(set(batch.req_ids)) == 2):
        left, right = map(int, batch.prefill_len_np)
        if (min(left, right) > 8 and left + right == batch.num_tokens
                and list(batch.query_start_loc_np) == [0, left, left + right]):
            pair = (batch.num_tokens, left)
''' + point)
patch("norm","198f5054e17138f25b827233f5fff6f6a6a6240b4fb651f7397494ecb0a2e715","width in (1, 4)","width > 0")
patch("qsa","6ff77ac34096346c1d19ba99b2ed30bed6abb3eed226c67fd320e4a4b515c31f","width in (1, 4)","width > 0")

s=(ROOT / FILES["utils"][0]).read_text()
assert sha256(s.encode()).hexdigest()=="715fb41770e44debb70523a8f9aec6d7a4cc5ba53169828a796def13aa8f1ce8"
a="        and k % 32 == 0 and m > 8 and bias is None"
assert s.count(a)==1
s=s.replace(a,"        and k % 32 == 0 and (m > 8 or (width > 8 and m == 1 and k == 2048)) and bias is None")
a='        logger.info_once("Radiance mixed4 linear rows=%d width=%d", n, width)'
assert s.count(a)==1
s=s.replace(a,'''        if m == 1:
            logger.info_once("IE027 joint gate rows=%d width=%d", n, width)
''' + a)
compile(s,"utils.py","exec")
write("utils", s)
