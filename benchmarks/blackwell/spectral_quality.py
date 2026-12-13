"""Fixed crops and detector-relative diagnostics for verified local PNGs. No automatic promotion."""
import argparse
from pathlib import Path
import json

import cv2
from PIL import Image, ImageDraw
import psutil

from paired_report import load
from perceptual_gate import compare, detections, diversity
from spectral_report import canonical


def panel(path, width, height):
    with Image.open(path) as im:
        return im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)


def eyes(path, boxes):
    # Display only. Metrics always use the full image in perceptual_gate.
    tiles = Image.new("RGB", (312, 120), "#151619")
    with Image.open(path) as im:
        for i, (_, (x0, y0, x1, y1)) in enumerate(sorted(boxes, key=lambda b: b[1][0])[:2]):
            cx, cy = round((x0 + x1) * im.width / 2), round((y0 + y1) * im.height / 2)
            w = max(40, round((x1 - x0) * im.width * 0.60))
            h = max(35, round((y1 - y0) * im.height * 0.70))
            eye = im.crop((cx-w, cy-h, cx+w, cy+h))
            eye.thumbnail((152, 118), Image.Resampling.LANCZOS)
            tiles.paste(eye, (156 * i + (156-eye.width)//2, (120-eye.height)//2))
    return tiles


def review(base, folders, target):
    control, rows, _ = load(base)
    names = [f"s{r['seed']}_n40.png" for r in rows[1:]]
    for folder in folders:
        graph, other, _ = load(folder)
        canonical(control, graph, folder.name)
        if [r["seed"] for r in rows] != [r["seed"] for r in other]:
            raise ValueError("unmatched seeds")
    render([base, *folders], names, target)


def render(sources, names, target):
    base = sources[0]
    if len({p.name for p in sources}) != len(sources) or not names:
        raise ValueError("expected distinct arms and measured images")
    target.mkdir(exist_ok=False)
    panels = [Image.new("RGB", (316*len(sources), 604), "#151619") for _ in names]
    for i, folder in enumerate(sources):
        results = {}
        for j, name in enumerate(names):
            path = str(folder / name)
            boxes = detections(path, "eye_yolov8s.pt")
            sheet = panels[j]
            ImageDraw.Draw(sheet).text((316*i+5, 4), folder.name, fill="white")
            sheet.paste(panel(path, 312, 456), (316*i, 21))
            sheet.paste(eyes(path, boxes), (316*i, 481))
            if i:
                result = compare(str(base / name), path)
                results[name] = result
                eye = result["refinement"]["eye"]
                print(folder.name, name, "composition", round(result["composition"]["thumb_ssim"], 3),
                      "eye count", eye["n_ref"], eye["n_cand"], "fixed SSIM",
                      [round(r["ssim_full"], 3) for r in eye["regions"]], "saturation delta",
                      round(result["candidate"]["saturation"] - result["reference"]["saturation"], 2), flush=True)
        with (target / (folder.name + ".json")).open("x", encoding="utf-8") as file:
            json.dump(dict(images=results, diversity=diversity([str(folder / n) for n in names]),
                           automatic_promotion=False, prompt_fidelity=None), file, indent=2, allow_nan=False)
    for sheet, name in zip(panels, names):
        sheet.save(target / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    cv2.setNumThreads(2)
    review(args.base, args.folders, args.target)
