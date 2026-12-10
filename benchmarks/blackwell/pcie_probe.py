"""Measure single-stream PCIe copies with pinned host memory using CUDA events."""

import argparse
import json
from statistics import median

import torch


def measure(copy, byte_count, repeats, rounds):
    for _ in range(3):
        copy()
    torch.cuda.synchronize()
    rates = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            copy()
        end.record()
        end.synchronize()
        seconds = start.elapsed_time(end) / 1000
        rates.append(byte_count * repeats / seconds / 1e9)
    return {"median_GB_per_s": median(rates), "repetitions_GB_per_s": rates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size-mib", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    if min(args.size_mib, args.repeats, args.rounds) < 1:
        parser.error("size, repetitions and rounds must be positive")
    if torch.cuda.get_device_capability() != (12, 0):
        parser.error("the measurement requires SM120")

    byte_count = args.size_mib * 1024**2
    host = torch.empty(byte_count, dtype=torch.uint8, pin_memory=True)
    host.fill_(1)
    device = torch.empty(byte_count, dtype=torch.uint8, device="cuda")
    results = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transfer_bytes": byte_count,
        "pinned_host_to_device": measure(
            lambda: device.copy_(host, non_blocking=True), byte_count, args.repeats, args.rounds
        ),
        "pinned_device_to_host": measure(
            lambda: host.copy_(device, non_blocking=True), byte_count, args.repeats, args.rounds
        ),
    }
    print(json.dumps(results, indent=2))
