"""Load installed Impact Subpack in a separate CPU process. No active ComfyUI session needed."""
import io
import json
import logging
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image
import psutil
import torch

from experimental_nodes.blackwell_detector import Observed
from protected_pair import evidence, risks

ROOT = Path(__file__).resolve().parents[2]


def monitor(folder, models, scratch):
    os.environ.update(YOLO_CONFIG_DIR=str(scratch), YOLO_OFFLINE="true")
    sys.path[:0] = [str(ROOT), str(ROOT / "custom_nodes/comfyui-impact-subpack")]
    from comfy_flags import init_flags
    init_flags("--cpu")
    import folder_paths
    folder_paths.set_user_directory(str(scratch))
    from modules.subcore import UltraBBoxDetector, load_yolo

    base = json.loads((folder / "fx_base.json").read_bytes())
    detectors = {}
    for stage, name in (("face", "face_yolov8m.pt"), ("eye", "eye_yolov8s.pt")):
        detectors[stage] = Observed(UltraBBoxDetector(load_yolo(str(models / name))), stage)
    records = []
    for seed in (441, 442, 448):
        for variant in ("base", "tcKF", "tc20_25"):
            trace = io.StringIO()
            handler = logging.StreamHandler(trace)
            logger = logging.getLogger()
            logger.setLevel(logging.INFO)
            logger.addHandler(handler)
            try:
                for stage, source, node in (("face", 91, "24"), ("eye", 92, "44")):
                    path = folder / f"out4_{variant}" / f"s{seed}_n{source}.png"
                    with Image.open(path) as f:
                        pixels = torch.from_numpy(np.array(f.convert("RGB"))).unsqueeze(0).float() / 255
                    settings = base[node]["inputs"]
                    d = detectors[stage]
                    d.setAux("face")
                    try:
                        d.detect(pixels, settings["bbox_threshold"], settings["bbox_dilation"],
                                 settings["bbox_crop_factor"], settings["drop_size"])
                    finally:
                        d.setAux(None)
            finally:
                logger.removeHandler(handler)
            boxes = evidence(trace.getvalue())
            scores = {stage: [item["score"] for item in data["items"]] for stage, data in boxes.items()}
            # No sampler was run. Feed equal counts to isolate only the detector part of the decision.
            counts = {stage: {"refined": len(s)} for stage, s in scores.items()}
            records.append(dict(seed=seed, variant=variant, **scores, risks=risks(boxes, counts),
                                sampler_executed=False))
    return records


if __name__ == "__main__":
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=ROOT / ".blackwell-runs") as work:
        print("BBOX_REPLAY", json.dumps(monitor(Path(sys.argv[1]), Path(sys.argv[2]), Path(work)), indent=2))
