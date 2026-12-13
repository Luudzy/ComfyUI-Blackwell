"""Replay corrected pre-eye PNGs on CPU. Measure SAM mask calls only, without sampling or GPU work."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from PIL import Image
import psutil
import torch

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "custom_nodes/comfyui-impact-pack"


@torch.inference_mode()
def replay(args, work):
    os.environ.update(YOLO_CONFIG_DIR=str(work), YOLO_OFFLINE="true")
    sys.path[:0] = [str(ROOT), str(PACK / "modules"), str(PACK),
                    str(ROOT / "custom_nodes/comfyui-impact-subpack"),
                    str(Path(__file__).parent / "experimental_nodes/blackwell_v2")]
    from comfy_flags import init_flags
    init_flags("--cpu")
    import folder_paths
    folder_paths.set_user_directory(str(work))
    from impact import core
    from modules.subcore import UltraBBoxDetector, load_yolo
    from sam_regions import for_regions

    graph = json.loads((args.folder / "fx_base.json").read_bytes())
    config = graph["44"]["inputs"]
    assert config["sam_detection_hint"] == "center-1"
    model = core.load_sam("vit_b", str(args.models / "sams/sam_vit_b_01ec64.pth"))
    assert model.device.type == "cpu" and not model.training
    model.sam_wrapper = core.SAMWrapper(model, is_auto_mode=False)
    shared = for_regions(model, core)
    det = UltraBBoxDetector(load_yolo(str(args.models / "ultralytics/bbox/eye_yolov8s.pt")))
    calls = []

    def count(_module, _inputs, _outputs):
        calls.append(1)

    original = core.sam_predict
    per_box = []

    def collect(*args, **kwargs):
        selected = original(*args, **kwargs)
        per_box.append([hashlib.sha256(np.ascontiguousarray(m)).hexdigest() for m in selected])
        return selected

    core.sam_predict = collect
    hook = model.image_encoder.register_forward_hook(count)
    try:
        for i, seed in enumerate(args.seeds):
            path = args.folder / "out4_base" / f"s{seed}_n92.png"
            with Image.open(path) as src:
                image = torch.from_numpy(np.array(src.convert("RGB"))).unsqueeze(0).float() / 255
            det.setAux("face")
            try:
                segs = det.detect(image, config["bbox_threshold"], config["bbox_dilation"],
                                  config["bbox_crop_factor"], config["drop_size"])
            finally:
                det.setAux(None)
            masks, regions = {}, {}
            row = dict(seed=seed, warmup=i == 0, boxes=len(segs[1]))
            for tag in (["original", "shared"] if i % 2 == 0 else ["shared", "original"]):
                sam = model if tag == "original" else shared
                calls.clear()
                per_box.clear()
                start = time.perf_counter()
                masks[tag] = core.make_sam_mask(sam, segs, image, config["sam_detection_hint"],
                                               config["sam_dilation"], config["sam_threshold"],
                                               config["sam_bbox_expansion"], config["sam_mask_hint_threshold"],
                                               config["sam_mask_hint_use_negative"])
                elapsed = time.perf_counter() - start
                assert len(calls) == (len(segs[1]) if tag == "original" else int(bool(segs[1])))
                assert len(per_box) == len(segs[1])
                regions[tag] = per_box.copy()
                row[tag] = dict(seconds=elapsed, encodes=len(calls))
            assert regions["shared"] == regions["original"]
            row["selected_per_box"] = list(map(len, regions["shared"]))
            assert torch.equal(masks["shared"], masks["original"])
            row["pixels"] = masks["shared"].numel()
            row["foreground"] = int(torch.count_nonzero(masks["shared"]))
            print("SAM_MASK", json.dumps(row), flush=True)
    finally:
        core.sam_predict = original
        hook.remove()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    args = p.parse_args()
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=ROOT / ".blackwell-runs") as work:
        replay(args, Path(work))
