"""Evaluate three step schedules without pooling different refinement workloads."""
import argparse
import json
from pathlib import Path

import cv2
import psutil

from paired_report import load, exclusion
from recover_dm import require
from sampling_v3 import STAGES, analyze
from spectral_quality import render


def verify_graph(reference, candidate):
    for key, steps in zip(STAGES, (16, 12, 8)):
        require(candidate[key]["inputs"]["steps"] == steps, "wrong alternate schedule")
        candidate[key]["inputs"]["steps"] = reference[key]["inputs"]["steps"]
    for key, node in reference.items():
        if "seed" in node["inputs"]:
            require("seed" in candidate[key]["inputs"], "missing seed")
            candidate[key]["inputs"]["seed"] = node["inputs"]["seed"]
    require(candidate == reference, "additional graph changes")


def review(reference, reduced, destination):
    require(reference.name == reduced.name == "BALANCED", "expected BALANCED")
    screen = analyze(reference)
    require(screen["study"]["option"] == "daily", "wrong comparison")
    graph, short, stats = load(reduced)
    verify_graph(json.loads((reference / "graph.json").read_bytes()), graph)
    seeds = screen["study"]["seeds"]
    require([row["seed"] for row in short] == seeds, "seed sequence")
    require(all(not row["instrumented"] for row in short), "instrumented study")
    names = [f"s{seed}_n40.png" for seed in seeds[1:]]
    control = {(row["arm"], row["seed"]): row for row in screen["rows"]}
    comparison = []
    for row in short[1:]:
        seed = row["seed"]
        a, b = control["control", seed], control["candidate", seed]
        for label, r in (("30/24/16", a), ("20/16/10", b), ("16/12/8", row)):
            crops = [r[n]["crops"] for n in ("face", "eye")]
            match = [a[n]["crops"] for n in ("face", "eye")] == crops
            print(seed, label, round(r["total"], 3), r["face"]["refined"], r["eye"]["refined"],
                  "same crop sizes", match, exclusion(a, r) or "counts matched", flush=True)
            comparison.append(dict(seed=seed, schedule=label, seconds=r["total"], crops=crops,
                                   same_sizes=match, excluded=exclusion(a, r)))
    render([reference / "control", reference / "candidate", reduced], names, destination)
    with (destination / "sampling.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(reference=screen, alternate=short, alternate_stats=stats, comparison=comparison,
                       labels={"control": "30/24/16", "candidate": "20/16/10", "BALANCED": "16/12/8"},
                       counterbalanced=["control", "candidate"]), stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("reduced", type=Path)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    cv2.setNumThreads(2)
    review(args.reference, args.reduced, args.directory)
