"""Compare post-processing paths only after validating the original graphs and server traces."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from paired_report import exclusion, report, load, remove_kv, remove_sam
from recover_dm import require


def deltas(left, right):
    with Image.open(left) as a, Image.open(right) as b:
        require(a.size == b.size and a.mode == b.mode == "RGB", "image mismatch")
        require(a.info.keys() == b.info.keys(), "lost metadata fields")
        hist = np.zeros(256, dtype=np.int64)
        for y in range(0, a.height, 128):
            box = (0, y, a.width, min(y+128, a.height))
            diff = np.abs(np.asarray(a.crop(box), dtype=np.int16) - np.asarray(b.crop(box), dtype=np.int16))
            hist += np.bincount(diff.ravel(), minlength=256)
        size = int(hist.sum())
        return dict(max_abs=int(hist.nonzero()[0][-1]), mae=float(hist @ np.arange(256)/size),
                    changed_channels=int(size-hist[0]), over_one=int(hist[2:].sum()),
                    channels=size, bytes=[left.stat().st_size, right.stat().st_size])


def compare(path, reference, candidate):
    a, refs, _ = load(path / reference)
    b, rows, _ = load(path / candidate)
    if candidate == "KV64":
        remove_kv(b)
    if candidate == "SAM1":
        remove_sam(b)
    if reference == "PNG1" and candidate in ("PNG4", "BLEND", "KV64", "SAM1"):
        require(b["40"]["inputs"]["format.compression_level"] == 1, "PNG level")
    elif candidate == "PNG1":
        require(b["40"]["inputs"].pop("format.compression_level") == 1, "PNG level")
    else:
        require(b["19"]["class_type"] == "BlackwellTrtUpscale", "upscaler")
        b["19"]["class_type"] = "ImageUpscaleWithModel"
    require(a == b, "unexpected graph difference between postprocessing variants")
    require([r["seed"] for r in rows] == [r["seed"] for r in refs], "unmatched seeds")
    result = {}
    for ref, row in zip(refs[1:], rows[1:]):
        name = f"s{row['seed']}_n40.png"
        data = deltas(path / reference / name, path / candidate / name)
        if candidate == "KV64":
            data["kv"] = row["kv"]
        if candidate == "SAM1":
            data["sam"] = row["sam"]
        reason = exclusion(ref, row)
        if any(ref[k]["crops"] != row[k]["crops"] for k in ("face", "eye")):
            reason = "different crop sizes"
        if reason:
            data["excluded"] = reason
        else:
            data["delta_s"] = {k: row["nodes"][k]-ref["nodes"][k] for k in ("2", "7", "24", "44", "19", "40")}
            data["total_delta_s"] = row["total"]-ref["total"]
        result[row["seed"]] = data
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--trt", choices=("TRT_KF", "TRT_STREAM"), default="TRT_KF")
    output = p.add_mutually_exclusive_group()
    output.add_argument("--png-stripes", action="store_true")
    output.add_argument("--blend", action="store_true")
    output.add_argument("--kv", action="store_true")
    output.add_argument("--sam", action="store_true")
    args = p.parse_args()
    root = args.folder
    if args.sam:
        print(json.dumps(compare(root, "PNG1", "SAM1"), indent=2))
        raise SystemExit
    if args.kv:
        print(json.dumps(compare(root, "PNG1", "KV64"), indent=2))
        raise SystemExit
    if args.blend:
        print(json.dumps(dict(build=json.loads((root / "BLEND" / "blend.json").read_bytes()),
                              merge=compare(root, "PNG1", "BLEND")), indent=2))
        raise SystemExit
    if args.png_stripes:
        print(json.dumps(compare(root, "PNG1", "PNG4"), indent=2))
        raise SystemExit
    out = dict(build=json.loads((root / args.trt / "build.json").read_bytes()),
               rrdb=compare(root, "HYPERSPEED", args.trt))
    if (root / "BALANCED").exists():
        out["profiles"] = report(root, ["BALANCED", "PNG1", "HYPERSPEED", args.trt])
        out["png"] = compare(root, "BALANCED", "PNG1")
    else:
        out["profiles"] = {k: dict(zip(("rows", "device"), load(root / k)[1:]))
                           for k in ("HYPERSPEED", args.trt)}
    print(json.dumps(out, indent=2))
