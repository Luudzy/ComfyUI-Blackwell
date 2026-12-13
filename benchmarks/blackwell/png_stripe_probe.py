"""Paired save benchmark on synthetic V3 fixture images. No sampling or GPU use."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys
import tempfile
import time
import zlib

import numpy as np
from PIL import Image
import psutil
import torch

from png_stripes import encode

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import comfy.cli_args  # noqa: E402
comfy.cli_args.args.cpu = True
from comfy_extras import nodes_images as nodes  # noqa: E402


def trial(x, workers, path, metadata):
    start = time.perf_counter()
    if workers:
        rgb = nodes._png_pixels(x, nodes._FORMAT_SPECS["png", "8-bit", 3])
        blob = encode(rgb, workers)
    else:
        blob = nodes._encode_image(x, "png", "8-bit", "sRGB", compression_level=1)
    blob = nodes.inject_png_metadata(blob, *metadata)
    with path.open("xb") as file:
        file.write(blob)
        file.flush()
        os.fsync(file.fileno())
    elapsed = time.perf_counter() - start
    return elapsed, len(blob)


def screen(source, scratch, lanes):
    with Image.open(source) as image:
        assert image.size == (3328, 4864) and image.mode == "RGB"
        pixels = np.array(image)
    src = torch.from_numpy(pixels).float().div_(255.0)
    x = src.movedim(-1, 0).contiguous().movedim(0, -1)
    info = ({"1": {"class_type": "EmptyImage", "inputs": {}}},
            {"workflow": {"nodes": [], "extra": {"unicode": "ação 🌿"}}, "other": [1, 2]})
    samples = {n: [] for n in lanes}
    sizes = {}
    reference = None
    for i in range(4):
        for n in lanes if i % 2 == 0 else reversed(lanes):
            path = scratch / f"{i}-{n}.png"
            elapsed, size = trial(x, n, path, info)
            with Image.open(path) as decoded:
                decoded.verify()
            with Image.open(path) as decoded:
                if not np.array_equal(np.asarray(decoded), pixels):
                    raise ValueError("pixel mismatch")
                if reference is None:
                    reference = decoded.info.copy()
                if decoded.info != reference or json.loads(decoded.info["workflow"]) != info[1]["workflow"]:
                    raise ValueError("metadata mismatch")
            samples[n].append(round(elapsed, 6))
            sizes[n] = size
            path.unlink()
    return {"seed": source.stem.split("_")[0], "layout": "planar", "exact_pixels_and_info": True,
            "bytes": sizes, "seconds": samples, "median_s": {k: median(v[1:]) for k, v in samples.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--workers", type=int, nargs="+", default=[2, 4])
    args = parser.parse_args()
    torch.set_num_threads(2)
    if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS"):
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    if psutil.virtual_memory().available < 4 << 30 or psutil.disk_usage(str(ROOT)).free < 3 << 30:
        raise RuntimeError("low memory or disk")
    with tempfile.TemporaryDirectory(dir=ROOT / ".blackwell-runs") as tmp:
        rows = [screen(p, Path(tmp), [0, *args.workers]) for p in args.images]
    print(json.dumps(dict(zlib=zlib.ZLIB_RUNTIME_VERSION, zero="PyAV PNG1", flush="fsync", rows=rows), indent=2))
