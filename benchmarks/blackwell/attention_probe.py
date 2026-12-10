"""Compare native PyTorch SDPA backends on Anima attention shapes."""

import argparse
import json
from statistics import median

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention


def benchmark(run, repeats, rounds):
    for _ in range(3):
        run()
    torch.cuda.synchronize()
    times = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            run()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / repeats)
    return times


def compare(dtype, repeats, rounds):
    order = [
        SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH,
    ]
    reports = []
    for query_tokens, key_tokens, masked in ((2304, 2304, False), (4096, 4096, False), (2304, 512, True)):
        query = torch.randn((2, 16, query_tokens, 128), device="cuda", dtype=dtype)
        key = torch.randn((2, 16, key_tokens, 128), device="cuda", dtype=dtype)
        value = torch.randn_like(key)
        mask = None
        if masked:
            mask = torch.arange(key_tokens, device="cuda").reshape(1, 1, 1, -1) < key_tokens * 3 // 4

        def run():
            return scaled_dot_product_attention(query, key, value, attn_mask=mask)

        with sdpa_kernel(order, set_priority=True):
            reference = run()
            default_times = benchmark(run, repeats, rounds)
        timings = {"upstream_order": {"samples_ms": default_times, "median_ms": median(default_times)}}
        for backend in order:
            with sdpa_kernel(backend):
                try:
                    result = run()
                    torch.cuda.synchronize()
                except RuntimeError as exc:
                    timings[backend.name] = {"unavailable": str(exc)}
                    continue

                diff = result.float().sub(reference.float()).abs()
                numerics = {
                    "bitwise_equal": torch.equal(result.view(torch.int16), reference.view(torch.int16)),
                    "max_abs": diff.max().item(), "mean_abs": diff.mean().item(),
                }
                del result, diff
                samples = benchmark(run, repeats, rounds)
                timings[backend.name] = {
                    "samples_ms": samples, "median_ms": median(samples),
                    "reduction_percent_vs_upstream_order": (median(default_times) - median(samples)) / median(default_times) * 100,
                    "numerics": numerics,
                }
        reports.append({
            "batch": 2, "heads": 16, "head_dim": 128, "query_tokens": query_tokens,
            "key_tokens": key_tokens, "masked": masked, "results": timings,
        })
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=5060)
    args = parser.parse_args()
    if min(args.repeats, args.rounds) < 1:
        parser.error("repetitions and rounds must be positive")
    if torch.cuda.get_device_capability() != (12, 0):
        parser.error("the measurement requires SM120")

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    torch.manual_seed(args.seed)
    with torch.inference_mode():
        print(json.dumps({
            "device": torch.cuda.get_device_name(), "torch": torch.__version__,
            "dtype": args.dtype, "seed": args.seed,
            "cases": compare(dtype, args.repeats, args.rounds),
        }, indent=2))
