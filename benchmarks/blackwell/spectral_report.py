"""Verify a fresh candidate against a separately recorded control. No pooled speedups."""
import argparse
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import json

from native_report import deltas
from paired_report import distribution, exclusion, load, remove_kv, remove_sam
from recover_dm import require
import spectral_profiles


def canonical(reference, graph, profile):
    control = deepcopy(reference)
    target = deepcopy(graph)
    if profile in spectral_profiles.PROFILES:
        spectral_profiles.install(control, profile)
    elif profile == "SAM1":
        remove_sam(target)
    elif profile == "KV64":
        remove_kv(target)
    else:
        require(profile in ("PNG4", "BLEND", "PNG1"), "unknown experiment")
    require(target == control, "unexpected graph difference")


def compare(base, candidate, pixels=True):
    require(base.name == "PNG1", "reference must be PNG1")
    control, refs, a_stats = load(base)
    graph, rows, b_stats = load(candidate)
    canonical(control, graph, candidate.name)
    require([r["seed"] for r in rows] == [r["seed"] for r in refs], "unmatched seed list")
    groups = defaultdict(list)
    samples = []
    for ref, row in zip(refs[1:], rows[1:]):
        name = f"s{row['seed']}_n40.png"
        result = {"seed": row["seed"], "face": row["face"], "eye": row["eye"],
                  "reference_counts": [ref[s]["refined"] for s in ("face", "eye")],
                  "dispatch": row.get("dispatch") or row.get("sam") or row.get("kv"),
                  "reference_s": ref["total"], "candidate_s": row["total"]}
        if pixels:
            result["pixels"] = deltas(base / name, candidate / name)
        reason = exclusion(ref, row)
        if reason:
            result["excluded"] = reason
        else:
            same = all(row[s]["crops"] == ref[s]["crops"] for s in ("face", "eye"))
            key = f"face={row['face']['refined']} eyes={row['eye']['refined']} same_crop_sizes={same}"
            groups[key].append((ref, row))
        samples.append(result)
    summaries = {}
    for name, pairs in groups.items():
        summaries[name] = dict(reference=distribution([r["total"] for r, _ in pairs]),
                               candidate=distribution([s["total"] for _, s in pairs]),
                               delta=distribution([s["total"] - r["total"] for r, s in pairs]),
                               node_deltas={key: distribution([s["nodes"][key] - r["nodes"][key] for r, s in pairs])
                                            for key in ("2", "7", "24", "44", "19", "40")})
    return dict(profile=candidate.name, warmup_s=[refs[0]["total"], rows[0]["total"]],
                control=a_stats, candidate=b_stats, samples=samples, groups=summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = compare(args.base, args.candidate)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    print(args.candidate.name, report["candidate"]["peak_vram_mib"], "MiB")
    for sample in report["samples"]:
        print(sample["seed"], round(sample["candidate_s"], 3), sample["pixels"]["changed_channels"],
              sample["pixels"]["max_abs"], sample.get("excluded", "matched"), sample["dispatch"])
    for group, stats in report["groups"].items():
        print(group, stats["candidate"], "delta", stats["delta"],
              {k: v["median_s"] for k, v in stats["node_deltas"].items()})
