import json

import pyarrow.parquet as pq

with open("mrcr.jsonl", "w") as out:
    for n in (4, 8):
        source = pq.ParquetFile(f"{n}.parquet")
        sizes = source.read(columns=["n_chars"]).to_pylist()
        idx = set()
        for approx in (32000, 64000, 128000, 214000):
            idx.update(
                sorted(
                    range(len(sizes)),
                    key=lambda i: abs(sizes[i]["n_chars"] - approx * 3.6),
                )[:3]
            )
        for i, b in enumerate(source.iter_batches(batch_size=1)):
            for (needles, row_id), target in {
                (4, 91): 245760,
                (8, 90): 245760,
                (8, 263): 500000,
            }.items():
                if (n, i) == (needles, row_id):
                    with open(f"{n}-{target}.row", "w") as fp:
                        print(json.dumps({"idx": i, **b.to_pylist()[0]}), file=fp)
            if i in idx:
                r = b.to_pylist()[0]
                print(json.dumps(dict(idx=i, **r)), file=out)
