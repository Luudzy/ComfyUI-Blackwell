"""Replay corrected V2 detector margins and V3 final-image regions without generating images."""
import hashlib
import json
from pathlib import Path
import sys

import cv2
import psutil

from perceptual_gate import detections, region_stats
from region_pairs import correspond

RESULTS = Path(__file__).resolve().parent / "results"


def fixed():
    runs = {}
    for name in ("tcKF", "tc20_25"):
        scores = json.loads((RESULTS / f"detector_margin_fixed_{name}.json").read_bytes())
        runs[name] = {s: {stage: correspond(row["ref"][stage], row["cand"][stage], 0.4)
                          for stage in ("face_in", "eye_in")} for s, row in scores.items()}
    return runs


def daily(root):
    records = json.loads((RESULTS / "v3_daily01.json").read_bytes())["report"]
    result = {}
    for base in records["BALANCED"]["rows"]:
        if base["warmup"]:
            continue
        seed = base["seed"]
        images, boxes = {}, {}
        result[seed] = {}
        for profile in ("BALANCED", "GUARD_KF", "HYPERSPEED"):
            row, = (r for r in records[profile]["rows"] if r["seed"] == seed)
            path = root / profile / f"s{seed}_n40.png"
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("changed image")
            images[profile] = cv2.imread(str(path))
            if images[profile].shape != (4864, 3328, 3):
                raise ValueError("invalid dimensions")
            boxes[profile] = {stage: detections(str(path), model) for stage, model in
                              (("face", "face_yolov8m.pt"), ("eye", "eye_yolov8s.pt"))}
            if profile == "BALANCED":
                continue
            result[seed][profile] = {
                stage: dict(refined=row[stage]["refined"], boxes=boxes[profile][stage],
                            assignment=correspond(ref, boxes[profile][stage], 0.25),
                            fixed_crops=region_stats(images["BALANCED"], images[profile], ref))
                for stage, ref in boxes["BALANCED"].items()
            }
    return result


if __name__ == "__main__":
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    cv2.setNumThreads(2)
    out = dict(corrected_inputs=fixed(), final_outputs=daily(Path(sys.argv[1])))
    print(json.dumps(out, indent=2))
