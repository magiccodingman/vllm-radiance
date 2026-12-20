#!/usr/bin/env python3
"""GPU-free regression check for open nested Qwen tool arguments."""

from __future__ import annotations

import argparse
import json
import os
from unittest.mock import patch
import xgrammar as xgr

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionToolsParam,
)
from vllm.tool_parsers.structural_tag_registry import (
    get_model_structural_tag,
)


def bridge_tool(arguments_schema: dict[str, object]) -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": "tool_call",
            "description": "Invoke a deferred tool.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "arguments": arguments_schema,
                },
                "required": ["name", "arguments"],
            },
        },
    }


def legacy_normalization() -> None:
    from vllm.tool_parsers.structural_tag_registry import _normalize_qwen_tool_schemas

    generic = bridge_tool({"type": "object"})
    tools = [generic]
    _normalize_qwen_tool_schemas(tools)

    parameters = generic["function"]["parameters"]  # type: ignore[index]
    assert isinstance(parameters, dict)
    # The function's root object remains exactly as supplied.
    assert "additionalProperties" not in parameters
    nested = parameters["properties"]["arguments"]  # type: ignore[index]
    assert nested == {"type": "object", "additionalProperties": True}

    # Idempotence and explicit caller intent are both preserved.
    _normalize_qwen_tool_schemas(tools)
    assert nested == {"type": "object", "additionalProperties": True}
    closed = bridge_tool({"type": "object", "additionalProperties": False})
    declared = bridge_tool(
        {
            "type": "object",
            "properties": {"ref": {"type": "string"}},
            "required": ["ref"],
        }
    )
    controls = [closed, declared]
    _normalize_qwen_tool_schemas(controls)
    assert closed["function"]["parameters"]["properties"]["arguments"] == {  # type: ignore[index]
        "type": "object",
        "additionalProperties": False,
    }
    assert "additionalProperties" not in (  # type: ignore[operator]
        declared["function"]["parameters"]["properties"]["arguments"]  # type: ignore[index]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native-registry", action="store_true")
    args = parser.parse_args()
    if not args.native_registry:
        legacy_normalization()

    # Exercise the public structural-tag builder as vLLM does for named calls.
    check_wire({"type": "object"}, (
        ("{}", True),
        (json.dumps({"ref": "e12", "nested": {"count": 1}, "items": [{"id": 3}]}), True),
        ("<parameter=ref>e12</parameter>", False),
        ("[]", False),
        ('{"ref":', False),
    ), native=args.native_registry)
    if args.native_registry:
        check_wire({"type": "object", "additionalProperties": False},
                   (("{}", True), ('{"ref":"e12"}', False)), native=True)
        check_wire({"type": "object", "properties": {"ref": {"type": "string"}},
                    "required": ["ref"]},
                   (('{"ref":"e12"}', True), ("{}", False), ('{"ref":2}', False)), native=True)
        check_integer_wire()
    print("qwen open nested-object structural-tag regression check: PASS")


def check_integer_wire():
    from vllm.exceptions import VLLMValidationError
    from vllm.sampling_params import SamplingParams, StructuredOutputsParams
    from vllm.v1.structured_output.backend_xgrammar import validate_xgrammar_grammar

    # A rounded floating export and the exact integer must accept identical
    # wire values. Only the former requires the explicit compatibility flag.
    limit = 2**63 - 1
    for maximum, setting in ((limit, "0"), (float(2**63), "1"), (limit, "1")):
        schema = {"type": "object", "properties": {
            "version": {"type": "integer", "minimum": 0, "maximum": maximum},
        }, "required": ["version"]}
        cases = [(json.dumps({"version": value}, separators=(",", ":")), expected)
                 for value, expected in ((-1, False), (0, True), (limit, True),
                                         (limit + 1, False), (str(limit), False))]
        with patch.dict(os.environ, {"RADIANCE_QWEN_INT64_BOUND_COMPAT": setting}):
            check_wire(schema, cases, native=True)

    # The same spelling as an exact integer expresses a different contract.
    # Preserve it through tag construction and reject it at validation.
    supplied = bridge_tool({"type": "object", "properties": {
        "version": {"type": "integer", "maximum": limit + 1},
    }, "required": ["version"]})
    supplied["function"]["strict"] = True
    tool = ChatCompletionToolsParam.model_validate(supplied)
    before = tool.model_dump()
    with patch.dict(os.environ, {"RADIANCE_QWEN_INT64_BOUND_COMPAT": "1"}):
        tag = get_model_structural_tag("qwen_3_coder", [tool], "auto", False)
        raw = tag.model_dump_json()
        assert str(limit + 1) in raw and tool.model_dump() == before
        params = SamplingParams(structured_outputs=StructuredOutputsParams(structural_tag=raw))
        try:
            validate_xgrammar_grammar(params)
        except VLLMValidationError as exc:
            assert "precision loss at 64-bit boundary" in str(exc.__cause__), exc
        else:
            raise AssertionError("Exact out-of-range integer was silently accepted")


def check_wire(schema, cases, *, native):
    check_contract(schema, cases, native=native, parameter=False)
    if native:
        check_contract(schema, cases, native=True, parameter=True)


def check_contract(schema, cases, *, native, parameter):
    options = {}
    if parameter:
        from vllm.tool_parsers.tool_strict_level import ToolStrictLevel

        options["strict_level"] = ToolStrictLevel.PARAMETER
    model = "qwen_3_coder"
    if native:
        from vllm.tool_parsers import ToolParserManager

        parser = ToolParserManager.get_tool_parser("qwen4")
        model = parser.structural_tag_model
        if model != "qwen_3_coder" or parser.supports_required_and_named:
            raise AssertionError(f"Unexpected Qwen4 named tool dispatch: {parser}, {model}")
    supplied = bridge_tool(schema)
    if not parameter:
        supplied["function"]["strict"] = True
    tool = ChatCompletionToolsParam.model_validate(supplied)
    choice = ChatCompletionNamedToolChoiceParam.model_validate(
        {"type": "function", "function": {"name": "tool_call"}}
    )
    original = tool.model_dump()
    tag = get_model_structural_tag(
        model=model,
        tools=[tool],
        tool_choice=choice,
        reasoning=True,
        **options,
    )
    assert tag is not None
    serialized = tag.model_dump_json()
    if native:
        # Reuse the same typed request. The registry must not leak schema
        # changes or generate a different grammar on repeated construction.
        repeated = get_model_structural_tag(model, [tool], choice, True, **options)
        assert repeated is not None and repeated.model_dump_json() == serialized
        assert tool.model_dump() == original
    else:
        assert '"additionalProperties":true' in serialized, serialized
    xgr.Grammar.from_structural_tag(serialized)

    # Use the supported compiler/matcher API rather than a removed testing-only
    # EBNF converter. Check the actual wire representation, independent of rule
    # names: nested objects stay JSON-braced; nested XML and wrong types reject.
    plain_tag = get_model_structural_tag(model, [tool], choice, False, **options)
    assert plain_tag is not None
    tokenizer = xgr.TokenizerInfo(
        [bytes([index]) for index in range(256)] + [b"<eos>"], stop_token_ids=[256]
    )
    compiled = xgr.GrammarCompiler(tokenizer, max_threads=2).compile_grammar(
        xgr.Grammar.from_structural_tag(plain_tag.model_dump_json())
    )
    assert tool.model_dump() == original
    for content, expected in cases:
        wire = ("<tool_call>\n<function=tool_call>\n"
                "<parameter=name>package_probe</parameter>\n"
                f"<parameter=arguments>{content}</parameter>\n"
                "</function>\n</tool_call>")
        matcher = xgr.GrammarMatcher(compiled)
        complete = (matcher.accept_string(wire) and matcher.accept_token(256)
                    and matcher.is_terminated())
        assert complete is expected, (content, complete)



if __name__ == "__main__":
    main()
