"""Print comparable IQ5R transfer results from sanitized receipts. CPU only."""
import json
from pathlib import Path


def summarize(path):
    receipt = json.loads(path.read_text())
    if (receipt["variant"] != path.stem or not receipt["restored"]
            or receipt["gdn"] != {"passed": True, "cases": 3}):
        raise ValueError(f"missing restoration or GDN check in {path}")
    expected = ["warm", "solo", "agents-2", "agents-8", "agents-24", "agents-24"]
    if [x["name"] for x in receipt["short"]] != expected:
        raise ValueError(f"unexpected panel in {path}")
    rates = [round(x["wall_tps"], 1) for x in receipt["short"][1:]]
    for wave in receipt["capacity"]:
        preemptions, = [v for k, v in wave["counters"].items()
                        if k.startswith("num_preemptions_total{")]
        if wave["submitted"] != wave["completed"]:
            raise ValueError(f"incomplete wave in {path}")
        yield [path.stem, *rates, wave["input_tokens"] + wave["output_tokens"],
               wave["submitted"], int(wave["peak_active"]), int(wave["peak_queued"]),
               round(wave["aggregate_output_tps"], 1), round(wave["p95_ttft_s"], 2),
               preemptions]


if __name__ == "__main__":
    print("arm solo C2 C8 C24a C24b total submitted active queued output_tps p95_ttft_s preemptions")
    for name in ("control", "dynamic", "chunk", "slots32"):
        for row in summarize(Path(__file__).with_name(name + ".json")):
            print(*row)
