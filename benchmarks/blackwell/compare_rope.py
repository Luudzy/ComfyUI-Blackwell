"""Compare exact output and CUDA times for the Cosmos/Anima RoPE embedding."""

import argparse
import importlib.util
import json
from pathlib import Path
from statistics import median

import torch


def load(root, name):
    path = root / "comfy" / "ldm" / "cosmos" / "position_embedding.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.VideoRopePosition3DEmb


def measure(run, repeats):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        run()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / repeats


def compare(reference, candidate, repeats, rounds):
    device = torch.device("cuda:0")
    models = [load(root, name)(head_dim=128, len_t=16, len_h=128, len_w=128, device=device)
              for root, name in ((reference, "reference_rope"), (candidate, "candidate_rope"))]
    cases = [
        ((2, 1, 48, 48, 2048), None, torch.bfloat16),
        ((1, 1, 64, 64, 2048), None, torch.bfloat16),
        ((2, 1, 44, 64, 2048), None, torch.float16),
        ((1, 8, 24, 40, 2048), 30, torch.bfloat16),
        ((1, 8, 24, 40, 2048), torch.tensor(18.0, device=device), torch.float16),
    ]
    result = {"device": torch.cuda.get_device_name(device), "torch": torch.__version__, "cases": []}
    for shape, fps, dtype in cases:
        def run(index):
            return models[index].generate_embeddings(shape, fps=fps, device=device, dtype=dtype)

        baseline, replacement = run(0), run(1)
        torch.testing.assert_close(baseline.view(torch.int32), replacement.view(torch.int32), rtol=0, atol=0)
        assert baseline.shape == replacement.shape and baseline.stride() == replacement.stride()
        for _ in range(20):
            run(0)
            run(1)
        torch.cuda.synchronize()

        samples = [[], []]
        for round_index in range(rounds):
            for index in (range(2) if round_index % 2 == 0 else reversed(range(2))):
                samples[index].append(measure(lambda: run(index), repeats))
        result["cases"].append({
            "shape": shape, "fps": None if fps is None else float(fps), "dtype": str(dtype),
            "bitwise_equal": True, "upstream_us": samples[0], "candidate_us": samples[1],
            "upstream_median_us": median(samples[0]), "candidate_median_us": median(samples[1]),
            "paired_median_reduction_percent": median([
                (before - after) / before * 100 for before, after in zip(*samples)
            ]),
        })
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1 or args.rounds < 1:
        parser.error("repeats and rounds must be positive")
    if torch.cuda.get_device_capability() != (12, 0):
        parser.error("the comparison requires SM120")
    with torch.inference_mode():
        print(json.dumps(compare(args.reference, args.candidate, args.repeats, args.rounds), indent=2))
