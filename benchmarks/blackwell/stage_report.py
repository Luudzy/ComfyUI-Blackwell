"""Aggregate profile_server hooks without counting nested operations twice."""
import argparse
from collections import Counter
import json
from pathlib import Path

from paired_report import load
from recover_dm import require


def summarize(events, total):
    seconds = Counter()
    counts = Counter()
    for e in events:
        require(0 <= e["exclusive"] <= e["seconds"], "invalid nested timing")
        counts[e["op"]] += 1
        seconds[e["op"]] += e["exclusive"]
    top = sum(e["seconds"] for e in events if e["parent"] is None)
    require(abs(top - seconds.total()) < 1e-5 and top <= total + 0.01, "incomplete or overlapping trace")
    require(counts["KSAMPLER.sample"] and counts["_encode_image"] == counts["tiled_scale"] == 1,
            "missing sampler, PNG or upscale")
    return dict(total_s=total, calls=dict(counts), exclusive_s=dict(seconds),
                sampling_s=[e["seconds"] for e in events if e["op"] == "KSAMPLER.sample"],
                other_than_sampling_s=total-seconds["KSAMPLER.sample"], unassigned_s=total-top,
                overlapping_gc_between_events_s=events[-1]["gc_total"]-events[0]["gc_total"])


def report(folder):
    _, rows, device = load(folder)
    result = {}
    for row in rows:
        require(row.get("instrumented"), "missing diagnostic flag")
        seed = row["seed"]
        calls = [json.loads(s) for s in (folder / f"s{seed}_calls.jsonl").read_text().splitlines()]
        summary = summarize(calls, row["total"])
        require(len(summary["sampling_s"]) == 1 + row["face"]["refined"] + row["eye"]["refined"], "sampling mismatch")
        result[seed] = dict(warmup=row["warmup"], face=row["face"], eye=row["eye"], **summary)
    return dict(device=device, runs=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    print(json.dumps(report(p.parse_args().folder), indent=2))
