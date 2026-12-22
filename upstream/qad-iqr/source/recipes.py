"""Build Muse trunk plans. Only sensitivity results may choose final widths."""

from pathlib import Path
import argparse, hashlib, json

root = Path(__file__).resolve().parents[1]
up = root / "source/radiance/data/recipes"


def make(widths=None):
    recipe = (up / "museglimmer-30b-iq4r-v4.recipe").read_text().splitlines()
    selected = [line.split() for line in recipe if line.startswith("blk.")]
    assert len(selected) == 7
    names = {
        f"blk.{i}." + line[0].split(".", 2)[2] for line in selected for i in range(52)
    }
    if widths is None:
        widths = {}
    if widths.keys() - names or any(v not in (4, 5) for v in widths.values()):
        raise ValueError("invalid descriptor")
    out = []
    for i in range(52):
        for rule in selected:
            name = rule[0].replace("*", str(i))
            width = widths.get(name, 5 if "attn_output" in name else 4)
            fields = [name, rule[1]]
            for x in rule[2:]:
                if x.startswith("codes="):
                    x = "codes=u" + str(width)
                if x.startswith("tcq_gain=") and "attn_output" not in name:
                    x = "tcq_gain=" + ("1.12" if width == 4 else "1.16")
                if not x.startswith("calib="):
                    fields.append(x)
            out.append(" ".join(fields + ["calib=$CALIB"]))
    assert len(set(x.split()[0] for x in out)) == 364
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--widths", type=Path)
    args = p.parse_args()
    plans = {
        "screen4": make(),
        "screen5": make({line.split()[0]: 5 for line in make()}),
    }
    if args.widths:
        plans["measured"] = make(json.loads(args.widths.read_text()))
    for name, lines in plans.items():
        assert all(line.count("calib=$CALIB") == 1 for line in lines)
        path = root / "recipes" / f"{name}.recipe"
        path.write_text(
            "# Target-only Muse 1.5 development plan. Requires all four calibration sites per layer.\n"
            + "\n".join(lines)
            + "\n"
        )
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
