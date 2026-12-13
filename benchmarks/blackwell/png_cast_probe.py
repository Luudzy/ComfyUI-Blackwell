"""Time 8-bit RGB quantization on CPU. Preserve truncation and the source tensor."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import time

import numpy as np
from PIL import Image
import psutil
import torch


def original(x):
    scaled = (x * 255.0).clamp(0, 255.0)
    return scaled.to(torch.int32).cpu().numpy().astype(np.uint8)


def direct(x):
    return (x * 255.0).clamp_(0, 255.0).to(torch.uint8).numpy()


def run(images, encode):
    methods = {"original": original, "direct": direct}
    if encode:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        import comfy.cli_args
        comfy.cli_args.args.cpu = True
        from comfy_extras import nodes_images
        real = nodes_images._png_pixels

        def encode_png(x, converter):
            nodes_images._png_pixels = converter
            try:
                data = nodes_images._encode_image(x, "png", "8-bit", "sRGB", compression_level=1)
                return nodes_images.inject_png_metadata(data, {"sample": "synthetic"}, {"workflow": {"nodes": []}})
            finally:
                nodes_images._png_pixels = real

        methods = {"original": lambda x: encode_png(x, lambda t, spec: original(t)), "direct": lambda x: encode_png(x, real)}
    rows = []
    for source in images:
        if psutil.virtual_memory().available < 4 << 30:
            raise RuntimeError("insufficient free RAM")
        with Image.open(source) as image:
            assert image.size == (3328, 4864) and image.mode == "RGB"
            src = torch.from_numpy(np.array(image)).float().div_(255.0)
        for layout in ("planar", "packed"):
            x = src.movedim(-1, 0).contiguous().movedim(0, -1) if layout == "planar" else src
            samples = {k: [] for k in methods}
            expected = None
            for pair in ("AB", "BA", "AB", "BA"):
                for key in pair:
                    name = "original" if key == "A" else "direct"
                    start = time.perf_counter()
                    out = methods[name](x)
                    elapsed = time.perf_counter() - start
                    digest = hashlib.sha256(out if encode else out.tobytes()).digest()
                    if expected is None:
                        expected = digest
                    if digest != expected:
                        raise RuntimeError("8-bit result changed")
                    samples[name].append(elapsed)
                    del out
            rows.append(dict(seed=source.stem.split("_")[0], layout=layout, exact=True, seconds=samples,
                             median_after_warmup={k: median(v[1:]) for k, v in samples.items()}))
    return dict(stage="encode_with_metadata" if encode else "cast", threads=torch.get_num_threads(),
                torch=torch.__version__, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", type=Path, nargs="+")
    p.add_argument("--encode", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS"):
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    print(json.dumps(run(args.images, args.encode), indent=2))
