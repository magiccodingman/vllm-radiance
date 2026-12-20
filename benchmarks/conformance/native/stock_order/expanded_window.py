"""Bound the existing forced-history projection experiment to one owner."""
import json
from pathlib import Path

ROOT = Path("/width-layer-captures")


def window():
    path = ROOT / "ie023-window.json"
    if not path.is_file():
        return 12298, 12298
    lower, upper = json.loads(path.read_text())
    if type(lower) is not int or type(upper) is not int or not 0 <= lower <= upper or upper-lower > 32:
        raise ValueError("invalid expanded witness interval")
    return lower, upper


def enabled():
    return (ROOT / "ie023-window.json").is_file()


def clean():
    return (ROOT / "ie023-clean").is_file()


def position():
    from vllm.forward_context import get_forward_context

    return getattr(get_forward_context(), "ie023_position", 12298)


def forward_size(actual, frozen):
    return 1 <= actual <= 4352 if enabled() else actual == frozen


def record_position():
    return f"-p{position()}" if enabled() else ""
