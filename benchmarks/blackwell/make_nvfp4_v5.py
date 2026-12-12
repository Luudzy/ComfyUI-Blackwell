"""Derive a checkpoint with selected linear weights stored as NVFP4 and optional static activation scales.

The source file is only read; the result is a local derived file (never publish it). Layers come from a sensitivity result
(--sens, keep layers whose end-to-end error is at most --max-err) or an explicit --layers list. --amax adds input_scale from
a stage_c calibration: scale = margin * max amplitude / (448 * 6). Without --amax activations are scaled dynamically.
Usage: python make_nvfp4_v5.py <src> <dst> (--sens sens.json --max-err 0.005 | --layers a,b) [--amax sens.json --margin 1.5]
"""
import argparse
import json
import sys

import safetensors
import safetensors.torch
import torch

sys.path.insert(0, __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..")))
from comfy.quant_ops import QuantizedTensor  # noqa: E402

F8_MAX, F4_MAX = 448.0, 6.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--sens")
    ap.add_argument("--max-err", type=float, default=0.005)
    ap.add_argument("--layers")
    ap.add_argument("--amax")
    ap.add_argument("--margin", type=float, default=1.5)
    a = ap.parse_args()
    if a.layers:
        layers = a.layers.split(",")
    else:
        b = json.load(open(a.sens))["stage_b"]
        layers = sorted(k for k, v in b.items() if v["rel_err"] <= a.max_err)
    amax = {}
    if a.amax:
        amax = {k: max(r["amax"] for r in v) for k, v in json.load(open(a.amax))["stage_c"].items()}
    with safetensors.safe_open(a.src, framework="pt") as f:
        metadata = f.metadata()
        sd = {k: f.get_tensor(k) for k in f.keys()}
    prefix = "model.diffusion_model." if any(k.startswith("model.diffusion_model.") for k in sd) else ""
    layout = "TensorCoreNVFP4Layout"
    for name in layers:
        key = prefix + name + ".weight"
        w = sd[key].to("cuda")
        packed = QuantizedTensor.from_float(w, layout, scale="recalculate")
        sd.update({n: v.cpu() for n, v in packed.state_dict(key).items()})
        sd[key.removesuffix("weight") + "comfy_quant"] = torch.tensor(list(json.dumps({"format": "nvfp4"}).encode()), dtype=torch.uint8)
        if name in amax:
            sd[key.removesuffix("weight") + "input_scale"] = torch.tensor(a.margin * amax[name] / (F8_MAX * F4_MAX), dtype=torch.float32)
    safetensors.torch.save_file(sd, a.dst, metadata=metadata)
    print("quantized", len(layers), "layers; static scales:", sum(n in amax for n in layers), "->", a.dst)


if __name__ == "__main__":
    main()
