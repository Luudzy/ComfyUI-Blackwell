"""Isolated SM120 screen of one real 4x-AnimeSharp RRDB. No model export or persistent GPU state."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from spandrel import ModelLoader
import torch
import pynvml as nv
import psutil
from torch import nn


def trt_block(trt, block, x, folder, level):
    """Build one fixed FP16 engine directly from the 15 convolutions in an ESRGAN RRDB."""
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20)
    config.builder_optimization_level = level
    params = []
    digest = hashlib.sha256()
    identity = (trt.__version__, torch.version.cuda, torch.cuda.get_device_name(),
                torch.cuda.get_device_capability(), tuple(x.shape), str(x.dtype), level, "rrdb-v1")
    digest.update(repr(identity).encode())

    def weights(value):
        data = value.detach().cpu().numpy().astype(np.float16, order="C")
        params.append(data)
        digest.update(data.tobytes())
        return data

    scale = weights(torch.tensor([0.2]).reshape(1, 1, 1, 1))
    factor = network.add_constant(scale.shape, scale).get_output(0)

    def residual(y, skip):
        scaled = network.add_elementwise(y, factor, trt.ElementWiseOperation.PROD).get_output(0)
        return network.add_elementwise(scaled, skip, trt.ElementWiseOperation.SUM).get_output(0)

    inp = network.add_input("features", trt.float16, tuple(x.shape))
    y = inp
    for rdb in (block.RDB1, block.RDB2, block.RDB3):
        if rdb.conv1x1 is not None:
            raise ValueError("unsupported ESRGAN+ residual")
        features = [y]
        for i in range(1, 6):
            layers = [m for m in getattr(rdb, f"conv{i}").modules() if not list(m.children())]
            conv = layers[0]
            if not (isinstance(conv, nn.Conv2d) and conv.kernel_size == (3, 3) and conv.stride == (1, 1)
                    and conv.padding == (1, 1) and conv.dilation == (1, 1) and conv.groups == 1):
                raise ValueError("unsupported convolution")
            if len(features) > 1:
                cat = network.add_concatenation(features)
                cat.axis = 1
                y = cat.get_output(0)
            layer = network.add_convolution_nd(y, conv.out_channels, conv.kernel_size, weights(conv.weight), weights(conv.bias))
            layer.padding_nd = conv.padding
            y = layer.get_output(0)
            if i != 5:
                if len(layers) != 2 or not isinstance(layers[1], nn.LeakyReLU):
                    raise ValueError("expected LeakyReLU")
                act = network.add_activation(y, trt.ActivationType.LEAKY_RELU)
                act.alpha = layers[1].negative_slope
                digest.update(repr(act.alpha).encode())
                y = act.get_output(0)
                features.append(y)
            elif len(layers) != 1:
                raise ValueError("unexpected activation on residual output")
        y = residual(y, features[0])
    result = residual(y, inp)
    result.name = "result"
    network.mark_output(result)
    result.dtype = trt.float16

    # Never deserialize a plan supplied by the user. Reuse only our in-process build.
    started = perf_counter()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT build failed")
    build = perf_counter() - started
    runtime = trt.Runtime(logger)
    started = perf_counter()
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    load = perf_counter() - started
    buf = torch.empty_like(x, memory_format=torch.contiguous_format)
    info = dict(version=trt.__version__, key=digest.hexdigest(), build_s=build, load_s=load,
                engine_bytes=len(bytes(plan)), context_bytes=engine.device_memory_size_v2,
                layers=engine.num_layers, builder_level=level)
    (folder / "build.json").write_text(json.dumps(info, indent=2))

    def execute(data):
        src = data.contiguous()
        if not context.set_tensor_address("features", src.data_ptr()) or not context.set_tensor_address("result", buf.data_ptr()):
            raise RuntimeError("TensorRT bindings failed")
        if not context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return buf.contiguous(memory_format=torch.channels_last)

    return execute, (runtime, engine, logger), info


def capture(fn, x):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    start = perf_counter()
    with torch.cuda.stream(stream):
        static = x.clone()
        for _ in range(3):
            fn(static)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = fn(static)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    capture_ms = (perf_counter() - start) * 1000

    def replay(data):
        static.copy_(data)
        graph.replay()
        return out.clone()

    return replay, capture_ms


def compare(reference, actual):
    error = actual.float() - reference.float()
    if not torch.isfinite(error).all().item():
        raise ValueError("non-finite features")
    return dict(exact=torch.equal(reference, actual), max_abs=error.abs().max().item(),
                relative_l2=(error.norm() / reference.float().norm()).item())


def measure(fn, x):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda.synchronize()
    t = perf_counter()
    start.record()
    out = fn(x)
    stop.record()
    stop.synchronize()
    return out, dict(host_ms=(perf_counter() - t) * 1000, cuda_ms=start.elapsed_time(stop))


def snapshot():
    device = nv.nvmlDeviceGetHandleByIndex(0)
    return dict(temperature=nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU),
                device_mib=nv.nvmlDeviceGetMemoryInfo(device).used >> 20,
                free_ram_mib=psutil.virtual_memory().available >> 20,
                disk_free_mib=psutil.disk_usage(str(Path.cwd())).free >> 20)


def screen(args):
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("expected SM120")
    args.out.mkdir(parents=True, exist_ok=False)
    # Match the FP16 convolutions in the fork's channels-last tile path.
    weights = torch.load(args.model, weights_only=True, map_location="cpu")
    model = ModelLoader().load_from_state_dict(weights).eval().model
    block = next(m for m in model.modules() if type(m).__name__ == "RRDB")
    first = next(m for m in model.modules() if isinstance(m, nn.Conv2d))
    first = first.to("cuda", dtype=torch.float16, memory_format=torch.channels_last)
    block = block.to("cuda", dtype=torch.float16, memory_format=torch.channels_last)
    with Image.open(args.source) as im:
        if im.size != (832, 1216):
            raise ValueError("expected pre-upscale image")
        image = torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1)[None].cuda().half() / 255
    inputs = [first(image[:, :, i:i + args.tile, :args.tile].contiguous(memory_format=torch.channels_last)).detach() for i in (0, 480)]
    x = inputs[0]
    refs = [block(t).detach() for t in inputs]
    observations = [snapshot()]
    methods = {"eager": block}
    before = torch.cuda.memory_reserved()
    methods["graph"], capture_ms = capture(block, x)
    report = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, shape=list(x.shape),
                  capture_and_warmup_ms=capture_ms, graph_reserved_delta=torch.cuda.memory_reserved() - before)
    if args.trt:
        sys.path.insert(0, str(args.trt.resolve()))
        import tensorrt_bindings as trt
        methods["trt"], resources, report["trt"] = trt_block(trt, block, x, args.out, args.level)
    report["validation"] = {k: [compare(ref, fn(data)) for ref, data in zip(refs, inputs)] for k, fn in methods.items()}
    if not all(r["exact"] for r in report["validation"]["graph"]):
        raise ValueError("graph replay mismatch")
    torch.cuda.synchronize()
    samples = {k: [] for k in methods}
    for i in range(12):
        observations.append(snapshot())
        for name in (list(methods) if i % 2 == 0 else reversed(methods)):
            _, timing = measure(methods[name], inputs[i % 2])
            samples[name].append(timing)
    report["monitor"] = observations
    report["samples"] = samples
    report["median_ms"] = {k: median(s["cuda_ms"] for s in v) for k, v in samples.items()}
    report["peak_allocator_bytes"] = torch.cuda.max_memory_allocated()
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report["median_ms"], report["validation"], flush=True)
    if args.profile:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                                    record_shapes=True) as prof:
            for name, fn in methods.items():
                with torch.profiler.record_function(name):
                    fn(x)
                    torch.cuda.synchronize()
        (args.out / "profile.txt").write_text(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))
        prof.export_chrome_trace(str(args.out / "trace.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trt", type=Path)
    parser.add_argument("--level", type=int, choices=range(6), default=2)
    parser.add_argument("--tile", type=int, choices=(128, 256, 512), default=512)
    parser.add_argument("--profile", action="store_true")
    torch.set_grad_enabled(False)
    args = parser.parse_args()
    owner = Path(__file__).resolve().parent / "handoff" / "owner.py"
    subprocess.run([sys.executable, owner, "gpu-acquire", "rrdb-native"], check=True)
    try:
        for process in psutil.process_iter(["name", "cmdline"]):
            if (process.info["name"] or "").lower().startswith("python") and any(
                Path(a).name in ("main.py", "paired_v2.py", "run_ws.py") for a in process.info["cmdline"] or []
            ):
                raise RuntimeError(f"another workload is active, PID {process.pid}")
        nv.nvmlInit()
        try:
            with torch.cuda.stream(torch.cuda.Stream()):
                screen(args)
        finally:
            nv.nvmlShutdown()
    finally:
        subprocess.run([sys.executable, owner, "gpu-release"], check=True)
