"""Opt-in Qwen4 renderer fallback for tokenizers lacking tool_choice."""
from hashlib import sha256
from pathlib import Path
import sysconfig

SOURCE = "8339cd4926e53da414f9ffa7de714e9d49a2f8c1a80f69003cb3e26d3e4b4081"
HOOK = '        tools = kwargs.pop("tools", None)\n'
BODY = '''        if (
            _radiance_required and tools and params.tool_choice == "required"
            and not supports_kw(
                tokenizer_cls.apply_chat_template, "tool_choice", allow_var_kwargs=False
            )
        ):
            # Keep the parsed conversation and tool definitions untouched.
            instruction = "For this response you must call " + (
                "one or more of the provided functions."
                if params.parallel_tool_calls else "exactly one of the provided functions."
            )
            conversation = [{"role": "system", "content": instruction}, *conversation]
'''


def patch(data):
    if sha256(data).hexdigest() != SOURCE:
        raise ValueError("unexpected Qwen4 renderer")
    text = data.decode()
    if text.count(HOOK) != 1:
        raise ValueError("unexpected tools boundary")
    text = text.replace(HOOK, HOOK + BODY)
    text += '\nfrom os import getenv as _radiance_getenv\n'
    text += '_radiance_required = _radiance_getenv("RADIANCE_QWEN4_REQUIRED") == "1"\n'
    compile(text, "qwen4.py", "exec")
    return text


if __name__ == "__main__":
    path = Path(sysconfig.get_path("purelib")) / "vllm/renderers/qwen4.py"
    path.write_text(patch(path.read_bytes()))
