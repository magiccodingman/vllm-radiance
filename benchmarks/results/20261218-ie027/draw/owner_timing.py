"""Aggregate the original paired client times, retaining cutoffs and failed grades."""
import json
import math

from owner_quality import ROOT, check, read, sources


def main():
    quality = json.loads((ROOT / "owner-quality.json").read_bytes())
    records = {name: read(name) for name in quality["source_sha256"]}
    check(sources == quality["source_sha256"])
    results = {}
    clients = json.loads((ROOT / "application-seconds.json").read_bytes())
    for arm in ("direct", "draft"):
        depth = records["four-quality.json"][arm]
        application = records["application.json"][arm]
        ef = [dict(row[arm], index=row["index"]) for row in records["ef-summary.json"]["rows"]]
        razor = records["razor-summary.json"][arm]
        times = {"depth": depth["client_seconds"], "application": application["seconds"],
                 "EF": sum(row["seconds"] for row in ef), "Razor": sum(row["seconds"] for row in razor)}
        check(all(math.isfinite(t) and t > 0 for t in times.values()))
        seconds = sum(times.values())
        tokens = (depth["output_tokens"] + application["completion_tokens"]
                  + sum(row["completion_tokens"] for row in ef + razor))
        client = clients[arm]
        check(client["source"] == records["application.json"]["receipts"][arm])
        check(all(math.isfinite(t) and t > 0 for t in client["seconds"]))
        check(sum(client["seconds"]) == times["application"])
        apps = [dict(row[arm], seconds=t, index=row["index"]) for row, t in
                zip(records["application.json"]["cases"], client["seconds"], strict=True)]
        capped = []
        for label, rows in (("application", apps), ("EF", ef), ("Razor", razor)):
            for row in rows:
                if row["finish"] == "length":
                    check(row["index"] in quality["panels"][label]["failed_indices"])
                    capped.append(row)
        cutoff_seconds = sum(row["seconds"] for row in capped)
        results[arm] = dict(panel_seconds=times, summed_client_seconds=seconds,
                            generated_tokens=tokens, tokens_per_client_second=tokens / seconds,
                            failed_cutoff_count=len(capped), failed_cutoff_seconds=cutoff_seconds,
                            failed_cutoff_time_percent=100 * cutoff_seconds / seconds,
                            failed_cutoff_tokens=sum(row["completion_tokens"] for row in capped),
                            passed=quality[arm], seconds_per_pass_including_failures=seconds / quality[arm])
    direct, draft = results["direct"], results["draft"]
    check(direct["generated_tokens"] == draft["generated_tokens"])
    check(sum(p["count"] for p in quality["panels"].values()) == quality["paired_final_answers"] == 42)
    ratio = draft["summed_client_seconds"] / direct["summed_client_seconds"]
    results.update(tasks=42, time_saved_percent=100 * (1 - ratio), observed_speedup=1 / ratio,
                   scope="Summed client times over separate starts. Includes reasoning, failures and prefill. Excludes grading and startup.")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
