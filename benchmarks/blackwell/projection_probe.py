"""Single-block screen on real V5 weights and synthetic activations. Never installs a patch."""
from collections import Counter
import argparse
import json
from pathlib import Path
from statistics import median, quantiles
import subprocess
import sys
import time

import psutil
import pynvml as nv
from safetensors import safe_open
import torch
import torch.nn.functional as F

from gpu_guard import Guard

OWNER = Path(__file__).resolve().parent / "handoff" / "owner.py"


def check(guard, device):
    guard.check()
    t = nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU)
    free = psutil.virtual_memory().available >> 20
    if t >= 85 or free < 1600:
        raise RuntimeError("temperature or RAM limit")
    return dict(temp=t, free_ram_mib=free, vram_mib=nv.nvmlDeviceGetMemoryInfo(device).used >> 20)


def quant_fp8(x):
    scale = x.abs().amax().float().clamp_min(1e-8) / 448
    return (x.float() / scale).clamp_(-448, 448).to(torch.float8_e4m3fn), scale


def build(mode, x, parts):
    from comfy_kitchen.backends import cuda as ck

    if mode.endswith("_one"):
        parts = [torch.cat(parts)]
    if mode.startswith("int8"):
        packed = [ck.quantize_int8_rowwise(w) for w in parts]
        return lambda: [ck.int8_linear(x, q, s, out_dtype=x.dtype) for q, s in packed]
    if mode == "w4a8_one":
        # Kitchen 0.2.43 returns correction before codebook. The linear op reverses them.
        q, rel, channel, correction, codebook = ck.quantize_w4a8_int8_weight(parts[0])
        return lambda: [ck.w4a8_int8_linear(x, q, rel, channel, codebook=codebook,
                                            correction=correction, out_dtype=x.dtype)]
    if mode == "fp8_one":
        q, sw = quant_fp8(parts[0])

        def run():
            a, sx = quant_fp8(x)
            return [torch._scaled_mm(a, q.T, scale_a=sx, scale_b=sw, out_dtype=x.dtype)]
        return run
    if mode.startswith("bf16"):
        x = x.bfloat16()
        parts = [w.bfloat16() for w in parts]
    return lambda: [F.linear(x, w) for w in parts]


def measure(fn, reference):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    samples = []
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(7):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(5):
            fn()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) / 5)
    scratch = torch.cuda.max_memory_allocated() - baseline
    output = fn()
    actual = torch.cat(output, dim=-1) if len(output) > 1 else output[0]
    diff = (actual.float() - reference.float())
    relative = diff.norm() / reference.float().norm().clamp_min(1e-9)
    finite = torch.isfinite(actual).all().item()
    result = dict(median_ms=median(samples), quartiles=quantiles(samples, n=4, method="inclusive"),
                  samples_ms=samples, temp_and_output_bytes=scratch, resident_bytes=baseline,
                  finite=finite, relative_l2=relative.item() if finite else None, strides=list(actual.stride()))
    del actual, diff, output
    try:
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities) as prof:
            fn()
            torch.cuda.synchronize()
        counts = Counter(e.name for e in prof.events() if str(e.device_type).endswith("CUDA"))
        result.update(device_events=sum(counts.values()), kernels=dict(counts))
    except RuntimeError as e:
        result["profile_error"] = str(e)[:180]
    return result


@torch.inference_mode()
def run(args, guard, device, log):
    import comfy_kitchen  # noqa: F401

    if torch.cuda.get_device_capability() != (12, 0):
        raise ValueError("requires SM120")
    torch.manual_seed(4619)
    with safe_open(args.model, framework="pt", device="cpu") as weights:
        prefix = "model.diffusion_model.blocks.0."
        for name, keys in [("qkv", ["self_attn." + k + "_proj" for k in "qkv"]),
                           ("up", ["mlp.layer1"]), ("down", ["mlp.layer2"])]:
            parts = [weights.get_tensor(prefix + key + ".weight").to(device="cuda", dtype=torch.float16) for key in keys]
            modes = ["fp16_one", "bf16_one", "int8_one", "fp8_one", "w4a8_one"]
            if name == "qkv":
                modes += ["fp16_split", "bf16_split", "int8_split"]
            for tokens in (960, 7904):
                x = torch.randn((tokens, parts[0].shape[1]), device="cuda", dtype=torch.float16)
                reference = torch.cat([F.linear(x, w) for w in parts], dim=-1)
                for mode in (modes if tokens == 960 else reversed(modes)):
                    if args.w4_only and mode != "w4a8_one":
                        continue
                    row = dict(role=name, tokens=tokens, mode=mode, k=x.shape[1], n=reference.shape[1],
                               resources=check(guard, device))
                    fn = None
                    try:
                        torch.cuda.synchronize()
                        t = time.perf_counter()
                        fn = build(mode, x, parts)
                        torch.cuda.synchronize()
                        row["prepare_ms"] = 1000 * (time.perf_counter() - t)
                        row.update(measure(fn, reference))
                    except (RuntimeError, ValueError, TypeError, AttributeError, NotImplementedError) as e:
                        row["unavailable"] = str(e)[:250]
                    finally:
                        del fn
                    print(json.dumps(row, allow_nan=False), file=log, flush=True)
                    print(name, tokens, mode, round(row.get("median_ms", 0), 4), row.get("device_events", "-"),
                          row.get("unavailable", "")[:95], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--w4-only", action="store_true", help="isolate the Kitchen W4A8 dispatch")
    args = p.parse_args()
    with Guard() as guard:
        guard.measure_desktop()
        guard.check()
        subprocess.run([sys.executable, OWNER, "gpu-acquire", "v4-projections"], check=True)
        try:
            nv.nvmlInit()
            try:
                with args.out.open("x", encoding="utf-8") as log:
                    run(args, guard, nv.nvmlDeviceGetHandleByIndex(0), log)
            finally:
                nv.nvmlShutdown()
        finally:
            subprocess.run([sys.executable, OWNER, "gpu-release"], check=True)
