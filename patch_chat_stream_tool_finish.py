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
    before = """        if delta is not None:
            delta = maybe_filter_parallel_tool_calls(delta, self.request)
        if finish_reason is not None:"""
    after = """        if delta is not None:
            delta = maybe_filter_parallel_tool_calls(delta, self.request)
            if delta.tool_calls:
                self.tools_streamed = True
        if finish_reason is not None:"""
    apply(path, before, after, after, "chat stream: count only visible tool calls")


if __name__ == "__main__":
    main()
