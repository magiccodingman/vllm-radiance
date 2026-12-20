"""Bind the live QKVZ checkpoint weight in both GDN dispatch paths."""
import argparse
import ast
from pathlib import Path


def with_weight(source):
    for output in ("projected_states_qkvz", "mixed_qkvz"):
        call = f'gdn_tap(self.prefix, "qkvz", {output})'
        if source.count(call) != 1:
            raise ValueError(f"ambiguous GDN tap for {output}")
        source = source.replace(call, call[:-1] + ", weight=self.in_proj_qkvz.weight)")
    ast.parse(source)
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    source = with_weight(args.source.read_text())
    with args.destination.open("x") as output:
        output.write(source)
