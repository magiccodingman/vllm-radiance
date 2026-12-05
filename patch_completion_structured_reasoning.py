#!/usr/bin/env python3
"""Apply structured-output constraints immediately on raw completions."""

from pathlib import Path
import sysconfig

from _patchlib import apply


def main():
    path = Path(sysconfig.get_path("purelib")) / "vllm/entrypoints/openai/completion/serving.py"
    before = """                    session_id=session_id,
                )

            generators.append(generator)"""
    after = """                    session_id=session_id,
                    # Raw completions return all generated text on one channel.
                    reasoning_ended=(
                        True if sampling_params.structured_outputs is not None else None
                    ),
                )

            generators.append(generator)"""
    apply(path, before, after, after, "raw completions: engage structured output at token one")


if __name__ == "__main__":
    main()
