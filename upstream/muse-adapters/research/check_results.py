"""Validate the held-out teacher bindings and the recorded release controls."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads((HERE / path).read_text())


def check_quality():
    expected = {"old", "priceHigh", "priceLegacy", "fourHigh", "priced_block"}
    files = sorted((HERE / "evidence").glob("heldout-*.json"))
    check(
        {p.stem.removeprefix("heldout-") for p in files} == expected,
        "held-out coverage",
    )
    for path in files:
        x = read(path)
        check(
            x["panel"] == "heldout"
            and x["token_sha"]
            == "d97eaada7a8a1a8a90b38e314f2119549cd7f230614435a580de9347785445e8",
            path,
        )
        check(
            x["teacher"]
            == {
                "adapter": "5a96309239365ba5189cc3a3032e94d6e5e796599368dabe01204f0a38fc8e54",
                "sha256": "4dd2fc37cc867a6d9716fb3961c2310a5872727c987fe75c54730282f899a62c",
            },
            path,
        )
        stats = x["comparisons"]["0->1"]["overall"]
        check(stats["n"] == 65536 and abs(stats["ppl"][0] - 3.478664993) < 1e-8, path)
        print(
            path.stem,
            *(
                round(stats[k], 6)
                for k in ["mean", "p99", "max", "top1", "flips_margin_gt_1"]
            ),
        )


def check_runtime():
    live = read("evidence/live.json")

    def outputs(name):
        rows = live[name]["switch"]
        check(len(rows) == 3 and rows[1]["sha"] == rows[2]["sha"], name)
        return [row["sha"] for row in rows]

    check(
        outputs("ctrl-bound") == outputs("ctrl-merged") != outputs("ctrl-base"),
        "historical pair",
    )
    for tp in (1, 2):
        check(
            outputs(f"checked-switch-{tp}-0") == outputs(f"full-switch-{tp}-0"),
            "edited pair",
        )
    for tier in ["IQ2R", "IQ2R-L", "IQ3R-S", "IQ3R", "IQ3R-L", "IQ4R"]:
        name = f"high-{tier}"
        outputs(name)
        check(live[name]["sidecar_lines"][0].startswith("36 entries"), name)
    for name in ["checked-dual-2-0", "g32-dual-2-15"]:
        rows = live[name]["switch"]
        check(len(rows) == 16, "incomplete cache panel")
        for alias in ["muse", "edited"]:
            long = [r for r in rows if r["model"] == alias and r["prompt"] == 1]
            check(len({r["sha"] for r in long}) == 1, alias)
            check(
                [r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in long]
                == [0] + [2048] * 5,
                alias,
            )
        check(rows[1]["sha"] != rows[4]["sha"], "non-discriminating outputs")
    print("Live controls, tier coverage and TP2 cache probes passed")


if __name__ == "__main__":
    check_quality()
    check_runtime()
