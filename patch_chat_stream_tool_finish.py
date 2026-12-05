#!/usr/bin/env python3
"""Count visible tool deltas when resolving the streaming finish reason."""
from pathlib import Path
import sysconfig

from _patchlib import apply


def main():
    path = Path(sysconfig.get_path("purelib")) / (
        "vllm/entrypoints/openai/chat_completion/stream_processor.py"
    )
    before = """            if delta is not None and delta.tool_calls:
                if self.keep_tool_calls:
                    self.tools_streamed = True
                else:
                    delta.tool_calls = []
                    if not delta.content and not delta.reasoning:
                        delta = None"""
    after = """            if delta is not None and delta.tool_calls and not self.keep_tool_calls:
                delta.tool_calls = []
                if not delta.content and not delta.reasoning:
                    delta = None"""
    apply(path, before, after, after, "chat stream: respect tool selection")
    before = """from vllm.entrypoints.serve.utils.tool_calls_utils import (
    maybe_filter_parallel_tool_calls,
    resolve_finish_reason,
)"""
    after = "from vllm.entrypoints.serve.utils.tool_calls_utils import resolve_finish_reason"
    apply(path, before, after, after, "chat stream: remove the stateless index filter")
    before = "        self.tools_streamed = False\n"
    after = before + "        self._first_tool_index: int | None = None\n"
    apply(path, before, after, after, "chat stream: track the first emitted tool")
    before = """        if delta is not None:
            delta = maybe_filter_parallel_tool_calls(delta, self.request)
        if finish_reason is not None:"""
    after = """        if delta is not None and delta.tool_calls:
            if self.request.parallel_tool_calls is False:
                if self._first_tool_index is None:
                    self._first_tool_index = delta.tool_calls[0].index
                delta.tool_calls = [
                    tool_call.model_copy(update={"index": 0})
                    for tool_call in delta.tool_calls
                    if tool_call.index == self._first_tool_index
                ]
            if delta.tool_calls:
                self.tools_streamed = True
        if finish_reason is not None:"""
    apply(path, before, after, after, "chat stream: count only visible tool calls")


if __name__ == "__main__":
    main()
