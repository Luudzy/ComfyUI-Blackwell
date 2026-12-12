"""Latency, error and executed kernels of every quantized linear path ComfyUI can load, on real Anima shapes.

Uses QuantizedTensor + torch.nn.functional.linear, the same path a derived checkpoint takes at runtime, so the timing
includes activation quantization and dispatch. Data is synthetic (gaussian weights, activations with outlier channels): it
measures speed and typical error, not the fidelity of a particular checkpoint.
Usage: python gemm_backends.py <out.json> [--formats a,b,...] [--quick]
"""
import argparse
import json
import statistics
import sys
import os

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from comfy.quant_ops import QuantizedTensor  # noqa: E402

LAYERS = {"qkvo": (2048, 2048), "mlp1": (8192, 2048), "mlp2": (2048, 8192), "xkv": (2048, 1024)}
TOKENS = {"main_cfg": 7904, "main": 3952, "face_cfg": 4512, "face": 2256, "eye_cfg": 2048, "eye": 1024}
FORMATS = {
    "fp16": None, "fp16_acc": None, "bf16": None,
    "nvfp4": ("TensorCoreNVFP4Layout", {"scale": "recalculate"}),
    "convrot_w4a4": ("TensorCoreConvRotW4A4Layout", {}),
    "w4a8_int8": ("AsymW4A8Int8Layout", {}),
    "fp8_e4m3": ("TensorCoreFP8E4M3Layout", {"scale": "recalculate"}),
    "int8_tw": ("TensorWiseINT8Layout", {}),
}


def make(fmt, w, x):
    if fmt in ("fp16", "fp16_acc"):
        return w.half(), x.half()
    if fmt == "bf16":
        return w.bfloat16(), x.bfloat16()
    layout, kw = FORMATS[fmt]
    return QuantizedTensor.from_float(w.half(), layout, **kw), x.half()


QUANTIZE_INPUT = {"nvfp4": "TensorCoreNVFP4Layout", "fp8_e4m3": "TensorCoreFP8E4M3Layout"}  # comfy.ops quantizes the activation for these


def bench(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def kernels(fn):
    from torch.profiler import ProfilerActivity, profile
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    ev = [(e.key, e.device_time_total) for e in prof.key_averages() if e.device_time_total > 0]
    ev.sort(key=lambda t: -t[1])
    return [(k[:90], round(t, 1)) for k, t in ev[:3]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--formats", default=",".join(FORMATS))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(0)
    res = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "rows": []}
    tok = {"main_cfg": 7904, "face_cfg": 4512, "eye_cfg": 2048} if a.quick else TOKENS
    for lname, (n, k) in LAYERS.items():
        w = torch.randn(n, k, device="cuda") * 0.02
        for tname, m in tok.items():
            if lname == "xkv" and m > 1024:
                m = 1024  # cross-attention keys/values see the text tokens, not the image tokens
            x = torch.randn(m, k, device="cuda")
            x[:, torch.randperm(k)[: max(1, k // 100)]] *= 20  # outlier channels
            ref = F.linear(x, w)
            for fmt in a.formats.split(","):
                row = {"layer": lname, "stage": tname, "M": m, "N": n, "K": k, "fmt": fmt}
                try:
                    torch.backends.cuda.matmul.allow_fp16_accumulation = fmt == "fp16_acc"
                    wq, xq = make(fmt, w, x)
                    if fmt in QUANTIZE_INPUT:
                        fn = lambda: F.linear(QuantizedTensor.from_float(xq, QUANTIZE_INPUT[fmt], scale=None), wq)
                    else:
                        fn = lambda: F.linear(xq, wq)
                    y = fn()
                    row["ms"] = round(bench(fn), 4)
                    row["tflops"] = round(2 * m * n * k / row["ms"] / 1e9, 1)
                    row["rel_err"] = round(((y.float() - ref).norm() / ref.norm()).item(), 4)
                    row["cos"] = round(F.cosine_similarity(y.float().flatten(), ref.flatten(), dim=0).item(), 5)
                    if tname == "main_cfg":
                        row["kernels"] = kernels(fn)
                except Exception as e:  # report unsupported shapes/formats instead of hiding them
                    row["error"] = f"{type(e).__name__}: {str(e)[:120]}"
                res["rows"].append(row)
                print(json.dumps({k: v for k, v in row.items() if k != "kernels"}), flush=True)
            del x, ref
        del w
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
