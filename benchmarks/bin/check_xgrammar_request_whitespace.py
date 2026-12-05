"""Exercise request-local JSON whitespace through the installed vLLM manager."""
from inspect import getattr_static
from types import SimpleNamespace

import xgrammar
from vllm.sampling_params import StructuredOutputsParams
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend
from vllm.v1.structured_output.request import StructuredOutputRequest

SCHEMA = {
    "type": "object",
    "properties": {
        "value": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        }
    },
    "required": ["value"],
}
DOCUMENT = r'{"value":{"text":"café \"quoted\" \\path"}}'
STOP = 128
VOCAB = [chr(i) for i in range(128)] + ["</s>", "é"]


def compile_request(manager, compact, object_mode):
    params = StructuredOutputsParams(
        json=None if object_mode else SCHEMA,
        json_object=True if object_mode else None,
        disable_any_whitespace=compact,
    )
    request = SimpleNamespace(
        structured_output_request=StructuredOutputRequest(params),
        sampling_params=SimpleNamespace(all_stop_token_ids={STOP}),
        request_id="synthetic-cpu-regression",
    )
    compile_grammar = StructuredOutputManager._create_grammar
    if isinstance(getattr_static(StructuredOutputManager, "_create_grammar"), staticmethod):
        return compile_grammar(request, manager.backend).matcher
    return compile_grammar(manager, request).matcher


def check_matcher(matcher, compact):
    assert matcher.accept_token(ord("{"))
    mask = xgrammar.allocate_token_bitmask(1, len(VOCAB))
    matcher.fill_next_token_bitmask(mask)
    assert bool((int(mask[0, 0]) >> ord("\n")) & 1) == (not compact)
    assert matcher.accept_token(ord("\n")) == (not compact)
    assert not matcher.accept_token(STOP), "Accepted EOS before the JSON closed"
    for char in DOCUMENT[1:]:
        token = VOCAB.index(char)
        assert matcher.accept_token(token), f"Rejected JSON character {char!r}"
    assert matcher.accept_token(STOP), "Rejected EOS after complete JSON"
    assert matcher.is_terminated()


def main():
    backend = object.__new__(XgrammarBackend)
    backend.compiler = xgrammar.GrammarCompiler(
        xgrammar.TokenizerInfo(VOCAB, stop_token_ids=[STOP]), max_threads=1
    )
    backend.vocab_size = len(VOCAB)
    backend.num_speculative_tokens = 0
    manager = SimpleNamespace(backend=backend)

    for global_compact in (False, True):
        backend.disable_any_whitespace = global_compact
        for object_mode in (False, True):
            for local_compact in (False, True, False, True):
                matcher = compile_request(manager, local_compact, object_mode)
                check_matcher(matcher, global_compact or local_compact)
                assert backend.disable_any_whitespace is global_compact
    print("XGrammar request isolation, JSON escapes, and termination verified")


if __name__ == "__main__":
    main()
