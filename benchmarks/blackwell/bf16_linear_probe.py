"""Measure BF16 linear layers at representative Anima denoiser sizes."""

import argparse
import json
from statistics import median

import torch
from torch.nn.functional import linear


def measure(input, weight, backend, repeats):
    torch.backends.cuda.preferred_blas_library(backend)
    for _ in range(4):
        linear(input, weight)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        linear(input, weight)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repeats


def kernels(inputs, weights, backend):
    torch.backends.cuda.preferred_blas_library(backend)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as trace:
        linear(inputs, weights)
        torch.cuda.synchronize()
    return sorted({event.name for event in trace.events() if event.device_type == torch.autograd.DeviceType.CUDA})


def compare(shapes, repeats, rounds, seed, profile):
    torch.manual_seed(seed)
    device = torch.device("cuda:0")
    backends = ("cublas", "cublaslt")
    results = []
    for tokens, in_features, out_features in shapes:
        inputs = torch.randn((tokens, in_features), device=device, dtype=torch.bfloat16)
        weights = torch.randn((out_features, in_features), device=device, dtype=torch.bfloat16) / in_features**0.5
        outputs = []
        for backend in backends:
            torch.backends.cuda.preferred_blas_library(backend)
            outputs.append(linear(inputs, weights))

        difference = outputs[0].float().sub(outputs[1].float()).abs()
        bitwise_equal = torch.equal(outputs[0].view(torch.int16), outputs[1].view(torch.int16))
        errors = {
            "bitwise_equal": bitwise_equal,
            "max_abs": difference.max().item(),
            "mean_abs": difference.mean().item(),
        }
        del outputs, difference

        timings = {backend: [] for backend in backends}
        for iteration in range(rounds):
            order = backends if iteration % 2 == 0 else reversed(backends)
            for backend in order:
                timings[backend].append(measure(inputs, weights, backend, repeats))

        results.append({
            "shape_m_k_n": (tokens, in_features, out_features),
            "errors": errors,
            "kernels": {backend: kernels(inputs, weights, backend) for backend in backends} if profile else None,
            "time_ms": timings,
            "median_ms": {backend: median(samples) for backend, samples in timings.items()},
            "paired_median_reduction_percent": median(
                (base - other) / base * 100 for base, other in zip(*(timings[b] for b in backends))
            ),
        })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=5060)
    parser.add_argument("--profile", action="store_true", help="Check actual kernels in separate calls")
    args = parser.parse_args()
    if min(args.repeats, args.rounds) < 1:
        parser.error("repetitions and rounds must be positive")
    if torch.cuda.get_device_capability() != (12, 0):
        parser.error("the measurement requires SM120")

    shapes = [(m, k, n) for m in (2304, 4608, 8192)
              for k, n in ((2048, 2048), (2048, 8192), (8192, 2048))]
    with torch.inference_mode():
        print(json.dumps({
            "device": torch.cuda.get_device_name(), "torch": torch.__version__,
            "precision": "bfloat16", "seed": args.seed,
            "results": compare(shapes, args.repeats, args.rounds, args.seed, args.profile),
        }, indent=2))
