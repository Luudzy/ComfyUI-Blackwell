"""Run isolated V5 Turbo servers sequentially, with one cold warmup per profile and verified PNGs."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

import psutil
import pynvml as nv

from gpu_guard import Guard
from paired_report import verify_kv, verify_sam
import protected_pair
import spectral_profiles as spectral
from recover_dm import check_image, require, verify_sampling
from run_ws import run
from sampling_v3 import DAILY, GRID, OPTIONS, REFERENCE, SAMPLERS, configure, plan
from workflow_audit import assign_prompts, NEGATIVE

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / ".blackwell-runs"
OWNER = Path(__file__).resolve().parent / "handoff" / "owner.py"
URL = "http://127.0.0.1:8190"
PROMPT = ("masterpiece, best quality, anime illustration, portrait of an adult woman in a navy winter coat, "
          "green eyes, short brown hair, looking at the viewer, soft daylight, snowy park background")
GUARDED = {"GUARD_K": ("2",), "GUARD_FACE": ("24",), "GUARD_EYE": ("44",), "GUARD_KF": ("2", "24")}
PROFILES = ("BALANCED", "HYPERSPEED", "QUALITY", "PORTABLE")
TRT = ("TRT_KF", "TRT_PNG", "TRT_STREAM")


def workflow(source, profile, loras=None, steps=REFERENCE, sampler="euler_ancestral"):
    graph = json.loads(source.read_bytes())
    require(graph["49"]["inputs"]["model_name"] == "One obsession_animaV5turbo.safetensors", "V5 Turbo required")
    for key in ("91", "92"):
        graph.pop(key, None)
    if loras:
        for nid, filename in zip(("22", "55"), loras):
            graph[nid]["inputs"]["lora_name"] = filename
    assign_prompts(graph, PROMPT, NEGATIVE)
    for nid, params in {
        "2": dict(steps=30, cfg=4.5, sampler_name="euler_ancestral", scheduler="normal"),
        "24": dict(guide_size=768, steps=24, denoise=0.4, bbox_threshold=0.4),
        "44": dict(guide_size=512, steps=16, denoise=0.45, bbox_threshold=0.4),
        "53": dict(width=832, height=1216, batch_size=1),
        "10": dict(model_name="4x-AnimeSharp.pth"),
        "40": dict(format="png"),
    }.items():
        require(params.items() <= graph[nid]["inputs"].items(), f"non-reference settings at {nid}")
    require(len(steps) == 3 and all(n in allowed for n, allowed in zip(steps, GRID)), "unknown schedule")
    for nid, n in zip(("2", "24", "44"), steps):
        graph[nid]["inputs"]["steps"] = n
    graph["2"]["inputs"]["sampler_name"] = sampler
    if profile in TRT:
        require(graph["19"]["class_type"] == "ImageUpscaleWithModel", "unexpected upscaler")
        graph["19"]["class_type"] = "BlackwellTrtUpscale"
    if profile == "KV64":
        require("text-kv" not in graph, "cache node collision")
        inputs = graph["2"]["inputs"]
        graph["text-kv"] = {"class_type": "BlackwellTextKV", "inputs": {"model": inputs["model"]}}
        inputs["model"] = ["text-kv", 0]
    if profile in spectral.PROFILES:
        spectral.install(graph, profile)
    if profile == "SAM1":
        eye = graph["44"]["inputs"]
        require("eye-sam" not in graph and eye["sam_detection_hint"] == "center-1", "unexpected eye settings")
        graph["eye-sam"] = {"class_type": "BlackwellSamRegions", "inputs": {"sam_model": eye["sam_model_opt"]}}
        eye["sam_model_opt"] = ["eye-sam", 0]
    if profile in ("PNG1", "PNG4", "BLEND", "KV64", "TRT_PNG", "SAM1"):
        graph["40"]["inputs"]["format.compression_level"] = 1
    if profile in ("HYPERSPEED", "PROTECTED", "TRT_KF", "TRT_STREAM"):
        for target, new, threshold in (("2", "102", 0.20), ("24", "103", 0.25)):
            require(new not in graph, "cache node collision")
            inputs = graph[target]["inputs"]
            graph[new] = {"class_type": "AnimaTeaCache", "inputs": {
                "model": inputs["model"], "threshold": threshold, "teacache_version": "v1 (Legacy Fast)",
                "adaptive_mode": True, "early_steps_factor": 0.4, "late_steps_factor": 1.8,
                "start_percent": 0, "end_percent": 1, "cache_device": "cuda"}}
            inputs["model"] = [new, 0]
        graph["40"]["inputs"]["format.compression_level"] = 1
    if profile == "PROTECTED":
        protected_pair.monitor_graph(graph)
    for nid in GUARDED.get(profile, ()):
        key = f"guard-{nid}"
        inputs = graph[nid]["inputs"]
        graph[key] = {"class_type": "BlackwellGuardedCache", "inputs": {
            "model": inputs["model"], "limit": 0.20, "budget": 1.20, "telemetry": True}}
        inputs["model"] = [key, 0]
    return graph


async def monitor(device, folder, guard):
    while True:
        guard.check()
        temp = nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU)
        ram = psutil.virtual_memory().available >> 20
        disk = shutil.disk_usage(folder).free >> 20
        mem = nv.nvmlDeviceGetMemoryInfo(device).used >> 20
        sample = [time.time(), temp, ram, mem, disk]
        with (folder / "monitor.jsonl").open("a") as f:
            print(json.dumps(sample), file=f)
        require(temp < 85 and ram > 1500 and disk > 3000, "resource limit reached")
        await asyncio.sleep(1)


async def batch(folder, profile, graph, seeds, portable, instrument=False, compare=None, *, client_check=None):
    root = portable / "ComfyUI" if profile == "PORTABLE" else ROOT
    python = portable / "python_embeded" / "python.exe" if profile == "PORTABLE" else Path(sys.executable)
    for sub in ("user", "input", "custom_nodes", "output"):
        (folder / sub).mkdir()
    extra = folder / "paths.yaml"
    extra.write_text(f"benchmark:\n  custom_nodes: {(ROOT / 'custom_nodes').as_posix()}\n", encoding="utf-8")
    cmd = [str(python), "-B", "-u", str(root / "main.py"), "--listen", "127.0.0.1", "--port", "8190",
           "--offline", "--disable-auto-launch", "--base-directory", str(folder), "--user-directory", str(folder / "user"),
           "--models-directory", str(portable / "ComfyUI" / "models"), "--extra-model-paths-config", str(extra),
           "--disable-all-custom-nodes", "--whitelist-custom-nodes", "ANIMA_BOOSTER", "comfyui-impact-pack", "comfyui-impact-subpack"]
    if instrument:
        require(profile != "PORTABLE", "instrumentation requires dev runtime")
        cmd[3:4] = [str(ROOT / "benchmarks/blackwell/profile_server.py"), "--out", str(folder / "detail.json"), "--"]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", YOLO_CONFIG_DIR=str(folder / "yolo"))
    if profile in TRT:
        lib = RUNS / "v2" / "trt-10.16.1"
        require((lib / "tensorrt_bindings").is_dir(), "missing isolated TRT target")
        env["PYTHONPATH"] = os.pathsep.join((str(lib), str(Path(__file__).resolve().parent)))
        env["BLACKWELL_RRDB_PROBE"] = str(folder)
        env["BLACKWELL_RRDB_STREAM"] = str(int(profile == "TRT_STREAM"))
    env.pop("BLACKWELL_KV_PROBE", None)
    if profile == "KV64":
        env["BLACKWELL_KV_PROBE"] = "64"
    env.pop("BLACKWELL_BLEND_PROBE", None)
    if profile == "BLEND":
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent)
        env["BLACKWELL_BLEND_PROBE"] = "1"
    env.pop("BLACKWELL_PNG_PROBE", None)
    if profile == "PNG4":
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent)
        env["BLACKWELL_PNG_PROBE"] = "4"
    if profile == "PCACHE_K":
        cmd.append("blackwell_pcache")
    if profile in GUARDED or profile in TRT or profile in spectral.MODES or profile in ("W8QKV", "VAE2D", "PNG4", "BLEND", "KV64", "SAM1", "PROTECTED"):
        with extra.open("a", encoding="utf-8") as paths:
            paths.write(f"guarded:\n  custom_nodes: {(Path(__file__).parent / 'experimental_nodes').resolve().as_posix()}\n")
        cmd.append("blackwell_detector" if profile == "PROTECTED" else "blackwell_v2")
    if profile == "PORTABLE":
        cmd.append("--windows-standalone-build")
    if profile in ("BALANCED", "HYPERSPEED", "PROTECTED", "PNG1", "PNG4", "BLEND", "KV64", "SAM1", *spectral.PROFILES, *TRT) or profile in GUARDED:
        cmd.extend(["--fast", "fp16_accumulation", "--use-ck-attention"])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 8190))
    log = folder / "server.log"
    with log.open("xb") as output:
        proc = psutil.Popen(cmd, cwd=folder, stdout=output, stderr=subprocess.STDOUT,
                            env=env)
    try:
        for _ in range(150):
            require(proc.poll() is None, f"startup failed: {log}")
            try:
                with urlopen(URL + "/system_stats", timeout=2) as response:
                    stats = json.load(response)
                break
            except OSError:
                await asyncio.sleep(1)
        else:
            raise TimeoutError(str(log))
        (folder / "system.json").write_text(json.dumps(stats))
        if client_check is not None:
            # Use a separate output contract. External clients provide no per-node WS timings.
            return await client_check(URL, folder, graph, seeds, log)
        base = graph
        jobs = plan(seeds, compare) if compare else [(None, seed) for seed in seeds]
        if profile == "PROTECTED":
            (folder / "seeds.json").write_text(json.dumps(seeds))
            jobs = [("candidate", s) for s in seeds]
        if compare:
            (folder / "study.json").write_text(json.dumps(dict(option=compare, seeds=seeds)))
        for index, (arm, seed) in enumerate(jobs):
            target = folder
            if profile == "PROTECTED":
                if arm == "candidate":
                    started = time.perf_counter()
                graph = base if arm == "candidate" else protected_pair.restore(base)
                target = folder / arm
                target.mkdir(exist_ok=True)
            if compare:
                graph = configure(base, compare, arm)
                target = folder / arm
                target.mkdir(exist_ok=True)
            for node in graph.values():
                if "seed" in node["inputs"]:
                    node["inputs"]["seed"] = seed
            trace = {}
            total, times = await asyncio.wait_for(run(URL, graph, seed, target, trace), timeout=400)
            files = list((folder / "output").rglob("*.png"))
            require(len(files) == index + 1, "unexpected saved PNG count")
            saved = max(files, key=lambda f: f.stat().st_mtime_ns)
            trace["output_mtime_s"] = saved.stat().st_mtime - trace["start_unix_s"]
            if instrument:
                shutil.copyfile(folder / "detail.json", folder / f"s{seed}_detail.json")
                (folder / "detail.json.jsonl").rename(folder / f"s{seed}_calls.jsonl")
            for key in ("2", "7", "24", "44", "19", "40"):
                require(times.get(key, 0) > 0, f"cached or missing node {key}")
            digest = check_image(target / f"s{seed}_n40.png", (3328, 4864), graph)
            text = log.read_text(errors="replace")
            section = text.split("got prompt")[-1]
            require("Prompt executed in" in section, "missing completion")
            require("Anima prepared for dynamic VRAM" in text, "no DynamicVRAM evidence")
            if profile in TRT:
                require(f"Blackwell RRDB tiles=6 built={int(index == 0)}" in section and "RRDB fallback" not in section,
                        "unexpected TensorRT fallback or invalidation")
            if profile == "KV64":
                verify_kv(section)
            if profile == "BLEND":
                require(section.count("Blackwell blend tiles=6 size=3328x4864") == 1, "missing C++ dispatch")
            if profile == "PNG4":
                require(section.count("Blackwell PNG stripes=4 size=3328x4864") == 1, "missing parallel PNG dispatch")
            face, eye = verify_sampling(section, graph)
            if profile in spectral.PROFILES:
                print("dispatch", spectral.dispatch(section, graph, profile), flush=True)
            if profile == "SAM1":
                verify_sam(section, eye)
            row = dict(profile=profile, arm=arm, seed=seed, warmup=index == 0, total=total, nodes=times,
                       face=face, eye=eye, trace=trace, instrumented=instrument or profile == "SPEC_TRACE",
                       sha256=digest, status="success")
            if profile == "PROTECTED":
                row["warmup"] = seed == seeds[0]
                row["regions"] = protected_pair.evidence(section)
                row["risk"] = protected_pair.risks(row["regions"], row)
                row["elapsed_checked_s"] = time.perf_counter() - started
                if arm == "candidate" and row["risk"]:
                    jobs.insert(index + 1, ("fallback", seed))
            with (folder / "data.jsonl").open("a") as f:
                print(json.dumps(row), file=f, flush=True)
                os.fsync(f.fileno())
            if profile == "PROTECTED":
                print(profile, seed, arm, "cumulative_s", round(row["elapsed_checked_s"], 2), row["risk"], flush=True)
            else:
                print(profile, seed, round(total, 2), face["refined"], eye["refined"], flush=True)
    finally:
        if proc.poll() is None:
            children = proc.children(recursive=True)
            for child in reversed(children):
                if child.is_running():
                    child.terminate()
            psutil.wait_procs(children, timeout=8)
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=10)


async def main(args, *, client_check=None):
    require(subprocess.check_output(["git", "-C", ROOT, "branch", "--show-current"]).strip() == b"blackwell-dev", "branch")
    with Guard() as guard:
        guard.measure_desktop()
        guard.check()
        nv.nvmlInit()
        try:
            await run_profiles(args, guard, client_check=client_check)
        finally:
            nv.nvmlShutdown()


async def run_profiles(args, guard, *, client_check=None):
    if client_check is not None:
        require(args.profiles == ["PNG1"] and args.daily and not args.instrument and not args.compare,
                "client integration uses the isolated daily PNG1 fixture")
    device = nv.nvmlDeviceGetHandleByIndex(0)
    require(nv.nvmlDeviceGetCudaComputeCapability(device) == (12, 0), "expected SM120")
    require(len(set(args.seeds)) == len(args.seeds) and len(args.seeds) > 1, "warmup plus unique seeds required")
    for p in psutil.process_iter(["name", "cmdline"]):
        if (p.info["name"] or "").lower() in ("python.exe", "pythonw.exe"):
            require(not any(Path(x).name in ("main.py", "run_ws.py", "make_nvfp4_v5.py", "layer_sensitivity_v2.py")
                            for x in (p.info["cmdline"] or [])), f"check PID {p.pid} before GPU use")
    require(args.name and args.name not in (".", "..") and Path(args.name).name == args.name, "expected a new run name")
    steps = DAILY if args.daily else tuple(args.steps or REFERENCE)
    if "PROTECTED" in args.profiles:
        require(args.daily and not args.instrument and args.sampler == SAMPLERS[0], "use the daily portrait fixture")
    if args.compare:
        require(not args.instrument and args.sampler == SAMPLERS[0] and args.profiles in (["BALANCED"], ["PNG1"]),
                "screen one uninstrumented BALANCED or PNG1 server at a time")
        plan(args.seeds, args.compare)
    v3 = (args.compare or args.daily or args.steps or args.instrument or args.sampler != "euler_ancestral"
          or set(args.profiles).intersection((*TRT, "PNG1", "PNG4", "BLEND", "KV64", "SAM1", *spectral.PROFILES)))
    folder = RUNS / ("v3" if v3 else "v2") / args.name
    folder.mkdir(parents=True, exist_ok=False)
    subprocess.run([sys.executable, OWNER, "gpu-acquire", "paired_v2"], check=True)
    try:
        for profile in args.profiles:
            guard.check()
            dest = folder / profile
            dest.mkdir()
            graph = workflow(args.source, profile, args.loras, steps, args.sampler)
            (dest / "graph.json").write_text(json.dumps(graph))
            watcher = asyncio.create_task(monitor(device, dest, guard))
            task = asyncio.create_task(batch(dest, profile, graph, args.seeds, args.portable, args.instrument,
                                             args.compare, client_check=client_check))
            done, pending = await asyncio.wait((watcher, task), return_when=asyncio.FIRST_COMPLETED)
            for job in pending:
                job.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for job in done:
                job.result()
    finally:
        subprocess.run([sys.executable, OWNER, "gpu-release"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--source", type=Path, default=RUNS / "dm" / "fx_base.json")
    parser.add_argument("--loras", nargs=2, help="LoRA file names at nodes 22 and 55, respectively")
    parser.add_argument("--portable", type=Path, default=Path("F:/ComfyUI_windows_portable"))
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="first seed is excluded as warmup")
    parser.add_argument("--profiles", nargs="+", choices=(*PROFILES, *spectral.PROFILES, *GUARDED, *TRT, "PNG1", "PNG4", "BLEND", "KV64", "SAM1", "PROTECTED"), default=PROFILES)
    strategy = parser.add_mutually_exclusive_group()
    strategy.add_argument("--daily", action="store_true", help="experimental 20/16/10, separate from the 30/24/16 reference")
    strategy.add_argument("--steps", type=int, nargs=3, metavar=("K", "FACE", "EYE"))
    strategy.add_argument("--compare", choices=OPTIONS, help="one counterbalanced sampling study per run")
    parser.add_argument("--sampler", choices=SAMPLERS, default="euler_ancestral")
    parser.add_argument("--instrument", action="store_true", help="synchronized diagnostic run, excluded from speed comparisons")
    asyncio.run(main(parser.parse_args()))
