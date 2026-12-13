"""Compare matched stock, QKV, GDN and combined cache producer receipts."""

import argparse
import json
from pathlib import Path


ARMS = ("both", "main_qkv", "gdn_qkvz")
SITES = {"main_qkv", "gdn_qkvz"}
STOCK = ("stock_cold", "stock_resume", "stock_repeat")
CANDIDATE = ("certified_cold", "certified_resume", "certified_repeat")


def assess(root):
    evidence = {arm: json.loads((root / f"{arm}.json").read_text()) for arm in ARMS}
    base = evidence["both"]
    if not all(row["prompt_sha256"] == base["prompt_sha256"] and row["prompt_tokens"] == 2177
               for row in evidence.values()):
        raise ValueError("Projection isolation inputs differ")
    summary = {}
    for arm, row in evidence.items():
        sites = {}
        for receipt in row["projection_receipts"]:
            rank, site = receipt["rank"], receipt["site"]
            identity = rank, site
            if identity in sites or rank not in (0, 1) or site not in SITES:
                raise ValueError("Duplicate or foreign projection receipt")
            expected = "cert" if arm in ("both", site) else "stock"
            if receipt["mode"] != expected or receipt["rows"] != 2177 or receipt["graph_mode"] != "NONE":
                raise ValueError("Projection arm executed an unexpected path")
            sites[identity] = expected
        if sites.keys() != {(rank, site) for rank in (0, 1) for site in SITES}:
            raise ValueError("Missing rank-local projection receipts")
        wire = row["wire_sha256"]
        for key in STOCK + CANDIDATE:
            if row["cached_tokens"][key] != (0 if key.endswith("_cold") else 2176):
                raise ValueError("Projection arm cache geometry changed")
        if any(wire[key] != base["wire_sha256"][key] for key in STOCK):
            raise ValueError("Stock control changed across projection arms")
        if wire["certified_resume"] != wire["certified_repeat"]:
            raise ValueError("Projection arm cache consumer was not repeatable")
        summary[arm] = {key: dict(exact_stock=wire[key] == wire[stock],
                                  exact_both=wire[key] == base["wire_sha256"][key],
                                  sha256=wire[key])
                        for key, stock in zip(CANDIDATE, STOCK, strict=True)}
    return dict(run=root.name, prompt_sha256=base["prompt_sha256"], stock_control_exact=True,
                comparisons=summary, wire_comparisons={arm: row["comparisons"] for arm, row in evidence.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(assess(parser.parse_args().root), indent=2))
