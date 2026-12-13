"""Separate the questions a candidate image set has to answer, instead of one PSNR number.

Levels reported per seed (reference dir vs candidate dir, same file names):
  pixel_equal        decoded pixels identical at full resolution
  numeric            PSNR / SSIM at 1/4 size (output changes are expected for stochastic samplers; low values are not "bad")
  composition        SSIM of heavily blurred 1/32 thumbnails, mean-colour layout distance, coarse edge-map overlap
  quality_nr         no-reference statistics of the candidate vs the reference: sharpness (Laplacian variance), high-frequency
                     energy, clipped pixels, colourfulness. A ratio near 1 means comparable rendering, not a "same image".
  refinement         face and eye counts, confidences, best and one-to-one IoUs (ultralytics, CPU)
  diversity          mean pairwise thumbnail distance inside each set (a candidate must not collapse the variety of the reference)
Prompt fidelity and style require separate visual review. Do not infer them from these statistics.
Usage: python perceptual_gate.py <ref_dir> <cand_dir> [glob] [out.json]
"""
import glob
import itertools
import json
import os
import sys

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from region_pairs import correspond, iou

MODELS = os.environ.get("BBOX_DIR", r"F:/ComfyUI_windows_portable/ComfyUI/models/ultralytics/bbox")
_det = {}


def detector(name):
    if name not in _det:
        from ultralytics import YOLO
        _det[name] = YOLO(os.path.join(MODELS, name))
    return _det[name]


def thumb(img, n=32):
    return cv2.GaussianBlur(cv2.resize(img, (img.shape[1] // n, img.shape[0] // n), interpolation=cv2.INTER_AREA), (0, 0), 1.0)


def layout(img):
    return cv2.resize(img, (8, 12), interpolation=cv2.INTER_AREA).astype(np.float32)


def nr_stats(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA)
    lap = float(cv2.Laplacian(small, cv2.CV_32F).var())
    f = np.abs(np.fft.rfft2(cv2.resize(g, (512, 768), interpolation=cv2.INTER_AREA).astype(np.float32) - g.mean()))
    h, w = f.shape
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(np.minimum(yy, h - yy) / (h / 2), xx / w)
    hf = float((f[r > 0.5] ** 2).sum() / max((f ** 2).sum(), 1e-12))
    b, gg, rr = [img[..., i].astype(np.float32) for i in range(3)]
    rg, yb = rr - gg, 0.5 * (rr + gg) - b
    colorful = float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))
    clipped = float(((g <= 2) | (g >= 253)).mean())
    return {"sharp": lap, "hf_energy": hf, "colorful": colorful, "clipped": clipped}


def detections(path, name):
    res = detector(name)(path, imgsz=640, conf=0.25, device="cpu", verbose=False)[0]
    return [(float(c), [float(v) for v in b]) for c, b in zip(res.boxes.conf.tolist(), res.boxes.xyxyn.tolist())]


def best_iou(da, db):
    return max((iou(a[1], b[1]) for a in da for b in db), default=0.0)


def region_stats(ref, cand, boxes):
    """Use the same full-resolution reference coordinates, even if a detection disappears."""
    h, w = ref.shape[:2]
    regions = []
    for score, box in boxes:
        x0, y0, x1, y1 = np.clip(box, 0, 1) * np.array([w, h, w, h])
        a, b = [img[int(y0):int(y1), int(x0):int(x1)] for img in (ref, cand)]
        if min(a.shape[:2]) < 7:
            continue
        ga, gb = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in (a, b))
        lab_a, lab_b = (cv2.cvtColor(img, cv2.COLOR_BGR2LAB) for img in (a, b))
        regions.append({"ref_conf": score, "box": box, "ssim_full": float(structural_similarity(ga, gb)),
                        "mean_abs_chroma_shift": float(cv2.absdiff(lab_a, lab_b)[..., 1:].mean()),
                        "luma_ref": float(ga.mean()), "luma_candidate": float(gb.mean()),
                        "contrast_ref": float(ga.std()), "contrast_candidate": float(gb.std()),
                        "sharp_ref": float(cv2.Laplacian(ga, cv2.CV_32F).var()),
                        "sharp_candidate": float(cv2.Laplacian(gb, cv2.CV_32F).var()),
                        "saturation_ref": float(cv2.cvtColor(a, cv2.COLOR_BGR2HSV)[..., 1].mean()),
                        "saturation_candidate": float(cv2.cvtColor(b, cv2.COLOR_BGR2HSV)[..., 1].mean())})
    return regions


def compare(ref, cand):
    r, c = cv2.imread(ref), cv2.imread(cand)
    if r is None or c is None:
        raise ValueError("image could not be decoded")
    if r.shape != c.shape:
        return {"error": f"shape {r.shape} vs {c.shape}"}
    out = {"pixel_equal": bool(np.array_equal(r, c))}
    a, b = [cv2.resize(x, (x.shape[1] // 4, x.shape[0] // 4), interpolation=cv2.INTER_AREA) for x in (r, c)]
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    out["numeric"] = {"psnr": 10 * np.log10(255 ** 2 / mse) if mse else None,
                      "ssim": float(structural_similarity(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)))}
    out["full_mae"] = float(cv2.absdiff(r, c).mean())
    for label, img in (("reference", a), ("candidate", b)):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        out[label] = {"luma": float(gray.mean()), "contrast": float(gray.std()),
                      "saturation": float(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].mean())}
    ta, tb = thumb(r), thumb(c)
    ea = cv2.Canny(cv2.cvtColor(ta, cv2.COLOR_BGR2GRAY), 20, 60) > 0
    eb = cv2.Canny(cv2.cvtColor(tb, cv2.COLOR_BGR2GRAY), 20, 60) > 0
    out["composition"] = {"thumb_ssim": float(structural_similarity(cv2.cvtColor(ta, cv2.COLOR_BGR2GRAY), cv2.cvtColor(tb, cv2.COLOR_BGR2GRAY))),
                          "layout_dist": float(np.abs(layout(r) - layout(c)).mean()), "edge_iou": float((ea & eb).sum() / max((ea | eb).sum(), 1))}
    sa, sb = nr_stats(r), nr_stats(c)
    out["quality_nr"] = {k: float(sb[k] / sa[k]) if sa[k] else None for k in ("sharp", "hf_energy", "colorful")} | {"clipped_ref": sa["clipped"], "clipped_cand": sb["clipped"]}
    ref_ref = {}
    for name in ("face_yolov8m.pt", "eye_yolov8s.pt"):
        da, db = detections(ref, name), detections(cand, name)
        ref_ref[name.split("_")[0]] = {"n_ref": len(da), "n_cand": len(db), "conf_ref": max((d[0] for d in da), default=0), "conf_cand": max((d[0] for d in db), default=0),
                                       "best_iou": best_iou(da, db), "regions": region_stats(r, c, da),
                                       "assignment": correspond(da, db, 0.25)}
    out["refinement"] = ref_ref
    return out


def diversity(paths):
    ts = [layout(thumb(cv2.imread(p))) for p in paths]
    return float(np.mean([np.abs(x - y).mean() for x, y in itertools.combinations(ts, 2)])) if len(ts) > 1 else None


def main():
    ref, cand = sys.argv[1], sys.argv[2]
    pattern = sys.argv[3] if len(sys.argv) > 3 else "s*_n40.png"
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ref, pattern)))
    candidates = sorted(os.path.basename(p) for p in glob.glob(os.path.join(cand, pattern)))
    if not names or names != candidates:
        raise SystemExit("missing or unmatched candidate/reference images")
    rows = {n: compare(os.path.join(ref, n), os.path.join(cand, n)) for n in names}
    if any("error" in row for row in rows.values()):
        raise SystemExit("resolution mismatch")
    out = {"images": rows, "diversity_ref": diversity([os.path.join(ref, n) for n in names]), "diversity_cand": diversity([os.path.join(cand, n) for n in names]),
           "prompt_fidelity": "not measured (no vision-language model installed)"}
    if len(sys.argv) > 4:
        with open(sys.argv[4], "x", encoding="utf-8") as file:
            json.dump(out, file, indent=1)
    for n, r in rows.items():
        if "error" in r:
            print(n, r["error"])
            continue
        q, comp, rf = r["quality_nr"], r["composition"], r["refinement"]
        print(f"{n} eq={r['pixel_equal']} psnr={r['numeric']['psnr']} ssim={r['numeric']['ssim']:.3f} | comp thumbSSIM={comp['thumb_ssim']:.2f} edgeIoU={comp['edge_iou']:.2f} layout={comp['layout_dist']:.1f}"
              f" | nr sharp={q['sharp']:.2f} hf={q['hf_energy']:.2f} col={q['colorful']:.2f} | face {rf['face']['n_ref']}/{rf['face']['n_cand']} iou={rf['face']['best_iou']:.2f} eye {rf['eye']['n_ref']}/{rf['eye']['n_cand']} iou={rf['eye']['best_iou']:.2f}")
        for stage in ("face", "eye"):
            match = rf[stage]["assignment"]
            print(stage, "worst reference IoU", match["worst_reference_iou"], "missing", match["missing"],
                  "additional", match["additional"])
    print("diversity ref/cand:", out["diversity_ref"], out["diversity_cand"])


if __name__ == "__main__":
    main()
