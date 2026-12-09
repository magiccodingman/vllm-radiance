from pathlib import Path


def test_mixed_wire_checks_value_type_and_tool_finish(monkeypatch):
    benchmarks = Path(__file__).parents[2]
    monkeypatch.syspath_prepend(str(benchmarks / "bin"))
    monkeypatch.syspath_prepend(str(benchmarks / "conformance" / "native" / "stock_order"))
    from run_mixed_wire_panel import parse_choice

    def response(message, reason):
        return {"choices": [{"message": message, "finish_reason": reason}]}

    assert parse_choice("json", response({"content": '{"count":3}'}, "stop"))["valid"]
    assert not parse_choice("json", response({"content": '{"count":3.0}'}, "stop"))["valid"]
    function = {"name": "lookup_city", "arguments": '{"city":"Tokyo"}'}
    call = {"tool_calls": [{"function": function}]}
    assert parse_choice("tool", response(call, "tool_calls"))["valid"]
    assert not parse_choice("tool", response(call, "stop"))["valid"]
