"""Detector confidence margins at the two Detailer entry points, for a reference run and a candidate run.
Needs the workflow outputs of SaveImage nodes 91 (after VAE decode, FaceDetailer input) and 92 (FaceDetailer output, EyeDetailer input).
CPU scores are diagnostic only. Verify actual crop and decode records in the Impact Pack logs.
Usage: python detector_margin.py <ref_dir> <cand_dir> <seeds comma> [out.json]
"""
import json
import os
import sys

from functools import lru_cache
from ultralytics import YOLO

from region_pairs import correspond

BB = os.environ.get("BBOX_DIR", r"F:/ComfyUI_windows_portable/ComfyUI/models/ultralytics/bbox")
THRESHOLD = 0.4


@lru_cache(maxsize=2)
def detector(name):
    return YOLO(os.path.join(BB, name))


def top(model, path):
    r = detector(model)(path, imgsz=640, conf=0.01, device="cpu", verbose=False)[0]
    boxes = sorted(zip(r.boxes.conf.tolist(), r.boxes.xyxyn.tolist()), reverse=True)[:3]
    return boxes


def main():
    ref, cand, seeds = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3].split(",")]
    out = {}
    for s in seeds:
        row = {}
        for tag, d in (("ref", ref), ("cand", cand)):
            p91, p92 = os.path.join(d, f"s{s}_n91.png"), os.path.join(d, f"s{s}_n92.png")
            row[tag] = {"face_in": top("face_yolov8m.pt", p91), "eye_in": top("eye_yolov8s.pt", p92)}
            row[tag]["margin_to_040"] = {stage: [c - THRESHOLD for c, _ in boxes] for stage, boxes in row[tag].items()}
        row["assignment"] = {stage: correspond(row["ref"][stage], row["cand"][stage], THRESHOLD)
                             for stage in ("face_in", "eye_in")}
        out[s] = row
        fmt = lambda t: f"face {t['face_in'][0][0] if t['face_in'] else 0:.2f} eye {t['eye_in'][0][0] if t['eye_in'] else 0:.2f} (n>=0.4: {sum(c >= THRESHOLD for c, _ in t['eye_in'])})"
        print(s, "REF", fmt(row["ref"]), "| CAND", fmt(row["cand"]))
    if len(sys.argv) > 4:
        with open(sys.argv[4], "x", encoding="utf-8") as file:
            json.dump(out, file, indent=1)


if __name__ == "__main__":
    main()
