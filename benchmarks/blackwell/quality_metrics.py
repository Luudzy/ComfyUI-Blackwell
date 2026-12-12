"""Compare two directories of PNGs with the same file names.

Reports PSNR and SSIM (grayscale, 1/4 size to keep it fast), plus luminance mean/contrast and saturation mean ratios,
which expose the washed-out look that PSNR alone can miss. LPIPS is not computed (not installed).
Usage: python quality_metrics.py <reference_dir> <candidate_dir> [glob] [out.json]
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
from skimage.metrics import structural_similarity


def load(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return cv2.resize(img, (img.shape[1] // 4, img.shape[0] // 4), interpolation=cv2.INTER_AREA)


def stats(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return gray.mean(), gray.std(), hsv[..., 1].mean()


def compare(ref, cand):
    a, b = load(ref), load(cand)
    if a.shape != b.shape:
        return {"error": f"shape {a.shape} vs {b.shape}"}
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    (ma, ca, sa), (mb, cb, sb) = stats(a), stats(b)
    return {"psnr": float(10 * np.log10(255 ** 2 / mse)) if mse else float("inf"), "ssim": float(structural_similarity(ga, gb)),
            "luma_ratio": float(mb / ma), "contrast_ratio": float(cb / ca), "saturation_ratio": float(sb / sa)}


def main():
    ref, cand = sys.argv[1], sys.argv[2]
    pattern = sys.argv[3] if len(sys.argv) > 3 else "s*_n40.png"
    rows = {}
    for p in sorted(glob.glob(os.path.join(ref, pattern))):
        q = os.path.join(cand, os.path.basename(p))
        if os.path.exists(q):
            rows[os.path.basename(p)] = compare(p, q)
    ok = [r for r in rows.values() if "psnr" in r]
    summary = {k: float(np.median([r[k] for r in ok])) for k in ("psnr", "ssim", "luma_ratio", "contrast_ratio", "saturation_ratio")} if ok else {}
    out = {"summary_median": summary, "n": len(ok), "images": rows}
    if len(sys.argv) > 4:
        json.dump(out, open(sys.argv[4], "w"), indent=1)
    print(json.dumps({"n": len(ok), **{k: round(v, 4) for k, v in summary.items()}}))


if __name__ == "__main__":
    main()
