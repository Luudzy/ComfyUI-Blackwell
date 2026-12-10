"""Compare matching, unprofiled ComfyUI benchmark runs by fixed seed."""

import argparse
import json
from pathlib import Path
from statistics import median


def workload(report):
    args = report["comfy_args"]
    output = args.index("--output-directory")
    user = args.index("--user-directory")
    return (
        report["workflow_sha256"],
        tuple(item for index, item in enumerate(args) if index not in (output + 1, user + 1)),
        report["model_inputs"],
        report["runtime"],
        report["environment"]["host"],
    )


def run_key(run):
    return run["cache"], run["seed"]


def pairs(reference, candidate):
    if any(report.get("error") for report in (reference, candidate)):
        raise ValueError("Cannot compare a failed benchmark report")
    if workload(reference) != workload(candidate):
        raise ValueError("Workflow, model files, runtime, host or ComfyUI options differ")
    runs = [{run_key(run): run for run in report["runs"] if not run["profile"]}
            for report in (reference, candidate)]
    if not runs[0] or runs[0].keys() != runs[1].keys():
        raise ValueError("Reports must have matching unprofiled phase/seed pairs")
    for key in runs[0]:
        yield runs[0][key], runs[1][key]


def compare(reference, candidate):
    results = []
    for before, after in pairs(reference, candidate):
        image_keys = ("node", "size", "mode", "pixels_sha256")
        signatures = [
            [tuple(image[key] for key in image_keys) for image in run["images"]]
            for run in (before, after)
        ]
        baseline, replacement = before["wall_seconds"], after["wall_seconds"]
        results.append({
            "cache": before["cache"], "seed": before["seed"],
            "baseline_seconds": baseline, "candidate_seconds": replacement,
            "time_reduction_percent": (baseline - replacement) / baseline * 100,
            "pixels_equal": signatures[0] == signatures[1],
        })
    result = {
        "reference": reference["commit"], "reference_diff_sha256": reference.get("tracked_diff_sha256"),
        "candidate": candidate["commit"], "candidate_diff_sha256": candidate.get("tracked_diff_sha256"),
        "paired_runs": results,
    }
    for phase in ("process_cold", "process_warm"):
        rows = [row for row in results if row["cache"] == phase]
        if rows:
            result[phase] = {
                "baseline_median_seconds": median(row["baseline_seconds"] for row in rows),
                "candidate_median_seconds": median(row["candidate_seconds"] for row in rows),
                "paired_median_time_reduction_percent": median(row["time_reduction_percent"] for row in rows),
                "all_pixels_equal": all(row["pixels_equal"] for row in rows),
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    result = compare(*[json.loads(path.read_text(encoding="utf-8")) for path in (args.reference, args.candidate)])
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if all(row["pixels_equal"] for row in result["paired_runs"]) else 1)
