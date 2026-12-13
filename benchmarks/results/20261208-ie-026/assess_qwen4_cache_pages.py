"""Compare the bounded Qwen4 before/after prefix-page observations."""

import argparse
import json
from pathlib import Path

from qwen_r9700_lab.state_producer_trace import compare_tensor_fingerprints

KINDS = {"convolution", "recurrent"}


def assess(root):
    off, on = (json.loads((root / f"{mode}.json").read_text()) for mode in ("off", "on"))
    for field in ("prompt_sha256", "prompt_tokens", "wire_sha256", "cached_tokens", "comparisons"):
        if off[field] != on[field]:
            raise ValueError(f"Observer changed {field}")
    if on["prompt_tokens"] != 2177:
        raise ValueError("Unexpected probe prompt geometry")
    output = []
    for rank in (0, 1):
        observed = {}
        for arm in ("stock", "cert"):
            rows = []
            for role, phase in (("primer", "after"), ("resume", "before")):
                row = json.loads((root / "pages" / f"{arm}-{role}-rank{rank}.json").read_text())
                request = f"ie026-cache-{arm}-{role}"
                if (arm, role) == ("cert", "primer"):
                    request = "ie026-mhm-cert-1401"
                page, = row["pages"]
                if (row["rank"] != rank or row["phase"] != phase or row["prefix_tokens"] != 2176
                        or not row["request"].startswith(f"cmpl-{request}-0")
                        or ".layers.2." not in page["layer"]
                        or page["selector"] != ("scheduled_mamba_checkpoint" if role == "primer"
                                                else "mamba_precopy_source")):
                    raise ValueError("Unexpected cache page observation identity")
                rows.append(page)
            after, before = rows
            if any(after[key] != before[key] for key in ("group", "layer", "block")):
                raise ValueError("Prefix observation moved to a different physical page")
            observed[arm] = dict(group=before["group"], layer=before["layer"], block=before["block"],
                                 tensors=before["tensors"], write_read=compare_tensor_fingerprints(
                                     after["tensors"], before["tensors"], required=KINDS))
        stock, cert = observed["stock"], observed["cert"]
        if (stock["group"], stock["layer"]) != (cert["group"], cert["layer"]):
            raise ValueError("Producer arms used different layer or cache group")
        output.append(dict(rank=rank, observations=observed,
                           producer_comparison=compare_tensor_fingerprints(
                               stock["tensors"], cert["tensors"], required=KINDS)))
    return dict(run=root.name, observer_wire_exact=True, prompt_sha256=on["prompt_sha256"], ranks=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(assess(parser.parse_args().run), indent=2))
