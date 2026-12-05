#!/usr/bin/env python3
"""Check real Qwen4 token parsing after an empty tool envelope."""
import argparse
import json

from transformers import AutoTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.chat_completion.stream_processor import ChatStreamProcessor
from vllm.parser import ParserManager
from vllm.tokenizers.detokenizer_utils import detokenize_incrementally


def decode_steps(tokenizer, ids):
    previous_tokens = None
    prefix_offset = read_offset = 0
    for end in range(1, len(ids) + 1):
        new, text, prefix_offset, read_offset = detokenize_incrementally(
            tokenizer, ids[:end], previous_tokens, prefix_offset, read_offset,
            skip_special_tokens=False, spaces_between_special_tokens=False,
        )
        if previous_tokens is None:
            previous_tokens = new
        else:
            previous_tokens.extend(new)
        yield text


def replay(parser_cls, tokenizer, ids, parallel, width):
    request = ChatCompletionRequest.model_validate({
        "model": "qwen4-fp8",
        "messages": [{"role": "user", "content": "Look up RevenueLine42."}],
        "tool_choice": "auto",
        "parallel_tool_calls": parallel,
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup_symbol",
                "parameters": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                    "additionalProperties": False,
                },
            },
        }],
    })
    parser = parser_cls(tokenizer, request.tools, chat_template_kwargs={"reasoning_effort": "off"})
    processor = ChatStreamProcessor(request, parser, enable_auto_tools=True, parser_cls=parser_cls)
    texts = list(decode_steps(tokenizer, ids))
    calls = {}
    for offset in range(0, len(ids), width):
        end = min(offset + width, len(ids))
        delta, finish = processor.step(
            "".join(texts[offset:end]), ids[offset:end],
            "stop" if end == len(ids) else None, None,
        )
        for call in (delta.tool_calls or ()) if delta else ():
            slot = calls.setdefault(call.index, {"name": "", "arguments": ""})
            slot["name"] += call.function.name or ""
            slot["arguments"] += call.function.arguments or ""
    assert finish == "tool_calls", (parallel, width, finish)
    return {
        index: (call["name"], json.loads(call["arguments"]))
        for index, call in calls.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=True)
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen4", reasoning_parser_name="qwen4",
        enable_auto_tools=True, tokenizer=tokenizer,
    )
    first = "lookup_symbol", {"name": "RevenueLine42"}
    second = "lookup_symbol", {"name": "RefundLine7"}
    call = "<tool_call><function=lookup_symbol><parameter=name>{}</parameter></function></tool_call>"
    for empty in (False, True):
        prefix = "<tool_call></tool_call>" if empty else ""
        text = prefix + call.format("RevenueLine42") + call.format("RefundLine7")
        ids = tokenizer.encode(text, add_special_tokens=False)
        assert ids.count(tokenizer.convert_tokens_to_ids("<tool_call>")) == 2 + empty
        for width in (1, 3, len(ids)):
            assert replay(parser_cls, tokenizer, ids, False, width) == {0: first}
            starting_index = int(empty)
            assert replay(parser_cls, tokenizer, ids, True, width) == {
                starting_index: first, starting_index + 1: second,
            }
    print("Qwen4 empty tool envelope: 12 token-stream cases passed")


if __name__ == "__main__":
    main()
