"""CPU candidate-image regression for interleaved request-local whitespace settings."""
from types import SimpleNamespace

import xgrammar
from vllm.sampling_params import StructuredOutputsParams
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend
from vllm.v1.structured_output.request import StructuredOutputRequest

schema = {"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]}
compiler = xgrammar.GrammarCompiler(xgrammar.TokenizerInfo([
    "{", "}", "\n", "\"", "value", ":", "x", ",", " ", "</s>",
], stop_token_ids=[9]), max_threads=1)
backend = object.__new__(XgrammarBackend)
backend.disable_any_whitespace = False
backend.compiler = compiler
backend.vocab_size = 10
backend.num_speculative_tokens = 0
manager = SimpleNamespace(backend=backend)


def compile_request(compact, object_mode=False):
    params = StructuredOutputsParams(json=None if object_mode else schema,
                                     json_object=True if object_mode else None,
                                     disable_any_whitespace=compact)
    request = SimpleNamespace(structured_output_request=StructuredOutputRequest(params),
                              sampling_params=SimpleNamespace(all_stop_token_ids={9}),
                              request_id="synthetic-cpu-regression")
    return StructuredOutputManager._create_grammar(manager, request).matcher


for object_mode in (False, True):
    flexible = compile_request(False, object_mode)
    compact = compile_request(True, object_mode)
    later_flexible = compile_request(False, object_mode)
    for matcher, allowed in [(flexible, True), (compact, False), (later_flexible, True)]:
        assert matcher.accept_token(0)
        mask = xgrammar.allocate_token_bitmask(1, 10)
        matcher.fill_next_token_bitmask(mask)
        assert bool((int(mask[0, 0]) >> 2) & 1) is allowed
        assert matcher.accept_token(2) is allowed
    assert not backend.disable_any_whitespace

backend.disable_any_whitespace = True
matcher = compile_request(False)
assert matcher.accept_token(0)
assert not matcher.accept_token(2)
print("request-local XGrammar mask and global compact default verified")
