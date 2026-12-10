"""Run an API-format image workflow against a local ComfyUI checkout."""

import argparse
import asyncio
import copy
from contextlib import ExitStack, nullcontext
import hashlib
import gc
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

from telemetry import DeviceSampler, environment, summarize


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--workflow", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sampler-node", default="7")
    parser.add_argument("--seeds", type=int, nargs="+", default=[5060, 5061, 5062, 5063])
    parser.add_argument("--profile-index", type=int)
    parser.add_argument("--comfy-arg", action="append", default=[])
    options = parser.parse_args()
    for argument in options.comfy_arg:
        flag = argument.split("=", 1)[0]
        if flag.startswith("--cache") or flag in {
            "--models-directory", "--output-directory", "--base-directory", "--user-directory",
            "--enable-assets", "--enable-manager", "--enable-agent",
        }:
            parser.error(f"{flag} is managed by the benchmark")
    if len(set(options.seeds)) != len(options.seeds):
        parser.error("seeds must be distinct so the execution cache cannot skip sampling")
    if options.profile_index is not None and not 0 <= options.profile_index < len(options.seeds):
        parser.error("profile-index must identify a run starting at index 0")
    return options



class Timeline:
    def __init__(self, torch, device):
        self.torch = torch
        self.device = device
        self.stages = []
        self.steps = []

    def event(self):
        event = self.torch.cuda.Event(enable_timing=True)
        event.record(self.torch.cuda.current_stream(self.device))
        return event

    def trace(self, stack, owner, attribute, name):
        original = getattr(owner, attribute)

        def measure(*args, **kwargs):
            start = self.event()
            wall_start = perf_counter()
            with self.torch.profiler.record_function("comfy_benchmark:" + name):
                result = original(*args, **kwargs)
            self.stages.append((name, start, self.event(), perf_counter() - wall_start))
            return result

        stack.enter_context(patch.object(owner, attribute, measure))

    def progress_callback(self, original):
        def prepare(*args, **kwargs):
            callback = original(*args, **kwargs)

            def measure(step, x0, x, total_steps):
                self.steps.append((step, self.event(), perf_counter()))
                callback(step, x0, x, total_steps)

            return measure

        return prepare

    def results(self, expected):
        indices = [step for step, _, _ in self.steps]
        if indices != list(range(expected)):
            raise RuntimeError(f"Sampler reported steps {indices}, expected {expected} consecutive steps")

        sampler = [stage for stage in self.stages if stage[0] == "sampler"]
        if len(sampler) != 1:
            raise RuntimeError(f"Expected one sampler invocation, got {len(sampler)}")
        _, start, end, _ = sampler[0]
        previous = start
        step_ms = []
        for _, event, _ in self.steps:
            step_ms.append(previous.elapsed_time(event))
            previous = event

        return {
            "steps": expected,
            "sampler_steps_per_second": expected / (start.elapsed_time(end) / 1000),
            "step_intervals_stream_ms": step_ms,
            "step_callback_wall_intervals_ms": [
                (right[2] - left[2]) * 1000 for left, right in zip(self.steps, self.steps[1:])
            ],
            "after_last_step_stream_ms": previous.elapsed_time(end),
            "stages": [
                {"name": name, "stream_ms": begin.elapsed_time(finish), "host_wall_ms": seconds * 1000}
                for name, begin, finish, seconds in self.stages
            ],
        }


def image_hashes(outputs, output_dir):
    from PIL import Image

    images = []
    for node_id, output in sorted(outputs.items()):
        for item in output.get("images", []):
            if item.get("type") != "output":
                continue
            path = output_dir / item["subfolder"] / item["filename"]
            with Image.open(path) as image:
                images.append({
                    "node": node_id,
                    "file": str(path),
                    "size": image.size,
                    "mode": image.mode,
                    "pixels_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                })
    if not images:
        raise RuntimeError("Expected at least one image from a SaveImage output")
    return images


async def run(options, report, paths):
    os.chdir(paths["repo"])
    sys.path.insert(0, str(paths["repo"]))
    (paths["output"] / "user").mkdir()
    sys.argv = [
        "main.py", "--offline", "--disable-all-custom-nodes",
        "--disable-assets", "--preview-method", "none",
        "--models-directory", str(paths["models"]),
        "--output-directory", str(paths["output"]),
        "--user-directory", str(paths["output"] / "user"), *options.comfy_arg,
    ]
    report["comfy_args"] = sys.argv[1:]
    startup = perf_counter()
    import comfy.options

    comfy.options.enable_args_parsing()
    import cuda_malloc  # Configures the CUDA allocator before Torch loads.
    from comfy.cli_args import args

    if args.cuda_device not in (None, "all"):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_device)
    elif args.default_device is not None and args.cuda_device != "all":
        devices = [args.default_device] + [index for index in range(32) if index != args.default_device]
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, devices))
    elif args.cuda_device is None:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    import main
    import execution
    import latent_preview
    import nodes
    import torch
    from comfy import memory_management, model_management, sd, utils

    device = model_management.get_torch_device()
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (12, 0):
        raise RuntimeError(f"Expected a CUDA SM120 device, got {device}")

    assets = main.default_asset_manager()
    server = main.server.PromptServer(asyncio.get_running_loop(), assets)
    main.hook_breaker_ac10a0.save_functions()
    try:
        await nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False)
        model_management.set_cudnn_benchmark()
    finally:
        main.hook_breaker_ac10a0.restore_functions()

    main.hijack_progress(server)
    total_ram_gib = model_management.total_ram / 1024
    executor = execution.PromptExecutor(
        server,
        asset_manager=assets,
        cache_type=execution.CacheType.RAM_PRESSURE,
        cache_args={"ram": min(10.0, max(2.0, total_ram_gib * 0.10)),
                    "ram_inactive": min(128.0, total_ram_gib)},
    )
    report["startup_seconds"] = perf_counter() - startup
    report["runtime"] = {
        "python": sys.version, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "cuda_arch_list": torch.cuda.get_arch_list(), "device": str(device),
        "gpu": torch.cuda.get_device_name(device), "capability": torch.cuda.get_device_capability(device),
        "allocator": torch.cuda.get_allocator_backend(), "aimdo_enabled": memory_management.aimdo_enabled,
        "allocator_peak_scope": "PyTorch allocator; CUDA mallocAsync can omit stats; AIMDO VBAR is separate",
        "pytorch_attention_enabled": model_management.pytorch_attention_enabled(),
        "packages": {name: metadata.version(name) for name in
                     ("comfy-kitchen", "comfy-aimdo", "transformers", "safetensors")},
    }

    prompt_template = json.loads(paths["workflow"].read_text(encoding="utf-8-sig"))
    report["workflow_sha256"] = hashlib.sha256(paths["workflow"].read_bytes()).hexdigest()
    report["model_inputs"] = {}
    model_inputs = {
        "unet_name": "diffusion_models", "clip_name": "text_encoders",
        "vae_name": "vae", "ckpt_name": "checkpoints", "lora_name": "loras",
    }
    for node in prompt_template.values():
        for key, name in node["inputs"].items():
            if key in model_inputs and isinstance(name, str):
                path = Path(main.folder_paths.get_full_path_or_raise(model_inputs[key], name))
                stat = path.stat()
                report["model_inputs"][f"{key}/{name}"] = {
                    "path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                }


    last_gc = None
    with DeviceSampler(torch.cuda.get_device_properties(device), ordinal=device.index) as telemetry:
        report["telemetry_available"] = telemetry.available
        for index, seed in enumerate(options.seeds):
            prompt = copy.deepcopy(prompt_template)
            sampler_inputs = prompt[options.sampler_node]["inputs"]
            sampler_inputs["seed"] = seed
            prompt_id = f"benchmark-{index}"
            valid, error, outputs, node_errors = await execution.validate_prompt(prompt_id, prompt, None)
            if not valid or node_errors:
                raise ValueError(f"Workflow failed validation: {error!r} {node_errors!r}")

            timeline = Timeline(torch, device)
            profile_path = paths["output"] / f"trace-{index}.json" if index == options.profile_index else None
            profiler = (
                torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
                ) if profile_path else nullcontext()
            )

            with ExitStack() as stack:
                timeline.trace(stack, nodes, "common_ksampler", "sampler")
                timeline.trace(stack, utils, "load_torch_file", "load_weights_file")
                timeline.trace(stack, model_management, "load_models_gpu", "load_models_gpu")
                timeline.trace(stack, sd, "load_lora_for_models", "apply_lora")
                timeline.trace(stack, sd.VAE, "encode", "vae_encode")
                timeline.trace(stack, sd.VAE, "decode", "vae_decode")
                stack.enter_context(patch.object(
                    latent_preview, "prepare_callback", timeline.progress_callback(latent_preview.prepare_callback)
                ))
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                before = telemetry.read()
                start = perf_counter()
                with profiler as trace, torch.inference_mode():
                    result = await executor.execute_async(prompt, prompt_id, execute_outputs=outputs)
                    torch.cuda.synchronize(device)
                end = perf_counter()
                after = telemetry.read()

            if not result.success:
                raise RuntimeError(f"Workflow execution failed, see ComfyUI log: {result.status_messages}")
            if profile_path:
                trace.export_chrome_trace(str(profile_path))
            samples = telemetry.between(start, end)
            elapsed = end - start
            images = image_hashes(result.history_result["outputs"], paths["output"])
            report["runs"].append({
                "index": index, "cache": "process_cold" if index == 0 else "process_warm",
                "seed": seed, "wall_seconds": elapsed, "profile": str(profile_path) if profile_path else None,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "allocated_after_bytes": torch.cuda.memory_allocated(device),
                "reserved_after_bytes": torch.cuda.memory_reserved(device),
                "telemetry_before": before,
                "telemetry_after": after,
                "telemetry": summarize(samples, len(images)),
                "samples": samples, "images": images,
                **timeline.results(sampler_inputs["steps"]),
            })
            print(f"Completed {prompt_id} seed={seed} wall={elapsed:.3f}s", flush=True)
            # Match idle prompt-worker maintenance between sequential submissions.
            if last_gc is None or perf_counter() - last_gc > 10:
                gc.collect()
                model_management.soft_empty_cache()
                main.hook_breaker_ac10a0.restore_functions()
                last_gc = perf_counter()


def main_entry():
    options = arguments()
    paths = {name: getattr(options, name).resolve() for name in ("repo", "models", "workflow", "output")}
    paths["output"].mkdir(parents=True, exist_ok=False)
    git = ["git", "-C", str(paths["repo"])]
    report = {
        "schema": 1,
        "checkout": str(paths["repo"]),
        "commit": subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip(),
        "tracked_diff_sha256": hashlib.sha256(subprocess.check_output(git + ["diff", "--binary", "HEAD"])).hexdigest(),
        "tracked_changes": subprocess.check_output(
            git + ["status", "--porcelain", "--untracked-files=no"], text=True
        ).splitlines(),
        "environment": environment(),
        "runs": [],
    }
    try:
        asyncio.run(run(options, report, paths))
    except (Exception, SystemExit) as exc:
        report["error"] = str(exc)
        raise
    finally:
        (paths["output"] / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main_entry()
