from types import SimpleNamespace
from unittest.mock import Mock

from vllm.entrypoints.generate.base.protocol import DeltaFunctionCall, DeltaMessage, DeltaToolCall
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionNamedToolChoiceParam
from vllm.entrypoints.openai.chat_completion.stream_processor import ChatStreamProcessor


def check(parallel, indices, reason, visible, expected, choice="auto"):
    request = SimpleNamespace(
        tool_choice=choice, tools=[object()], parallel_tool_calls=parallel, include_reasoning=True
    )
    parser = Mock()
    parser.parse_delta.return_value = DeltaMessage(tool_calls=[
        DeltaToolCall(index=index, function=DeltaFunctionCall(name="lookup_symbol", arguments="{}"))
        for index in indices
    ])
    processor = ChatStreamProcessor(
        request, parser, enable_auto_tools=True,
        parser_cls=SimpleNamespace(tool_parser_cls=object),
    )
    first = processor.step("tool", [100], None, None)
    got = [call.index for call in (first.delta.tool_calls or ())] if first.delta else []
    assert got == visible, (got, visible)
    parser.parse_delta.return_value = DeltaMessage()
    if parallel is False and visible:
        # A later tool can arrive on a separate chunk while the selected tool
        # also emits another argument fragment.
        selected = indices[0]
        parser.parse_delta.return_value = DeltaMessage(tool_calls=[
            DeltaToolCall(index=selected, function=DeltaFunctionCall(arguments="payload")),
            DeltaToolCall(index=max(indices) + 1, function=DeltaFunctionCall(name="ignored")),
        ])
        second = processor.step("fragment", [101], None, None)
        assert [(call.index, call.function.arguments) for call in second.delta.tool_calls] == [
            (0, "payload")
        ]
        parser.parse_delta.return_value = DeltaMessage()
    final = processor.step("", [], reason, None)
    assert final.finish_reason == expected, (final, expected)


check(False, [], "stop", [], "stop")
check(False, [1], "stop", [0], "tool_calls")
check(False, [0, 1], "stop", [0], "tool_calls")
check(True, [1], "stop", [1], "tool_calls")
check(False, [0], "length", [0], "length")
check(False, [0], "stop", [], "stop", choice="none")
named = ChatCompletionNamedToolChoiceParam.model_validate(
    {"type": "function", "function": {"name": "lookup_symbol"}}
)
check(False, [0], "stop", [0], "stop", choice=named)
print("Seven pinned-image stream finish cases passed.")
