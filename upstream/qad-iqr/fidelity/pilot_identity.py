import json
from pathlib import Path

from compose import transfer

from pilot_error import LAYERS, SITES, pilot
from pricing.prices import BASE, LOW, donor, width

orig = pilot("original")


def sha(d, key):
    r = d.items[key]
    with d.path.open("rb") as f:
        return transfer(f, r[16], r[17])


results = {}
for i in LAYERS:
    for site in SITES:
        k = f"blk.{i}.{site}.weight"
        matches = {}
        for label in [LOW, BASE]:
            d = donor(label)
            if width(d, k) != 3:
                continue
            matches[label] = {
                "descriptor": orig.obj.enc(orig.obj.items[k]) == d.enc(d.items[k]),
                "payload": sha(orig.obj, k) == sha(d, k),
            }
        results[k] = {"hash": sha(orig.obj, k), "matches": matches}
        print(k, matches, flush=True)
Path("evaluation/encoding-identity.json").write_text(json.dumps(results, indent=2))
