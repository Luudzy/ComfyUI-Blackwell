"""Full ComfyUI compatibility probe. Requires the paired_v2 guard and synthetic PNG1 fixture."""
import argparse
import asyncio
import json
from pathlib import Path
import re
import sys
import time
from urllib.request import urlopen


async def exercise(base, folder, graph, seeds, log):
    from recover_dm import check_image, require, verify_sampling
    from native_report import deltas
    from workflow_audit import problems

    require(base == "http://127.0.0.1:8190" and not problems(graph), "invalid fixture")
    for index, seed in enumerate(seeds):
        for node in graph.values():
            if "seed" in node["inputs"]:
                node["inputs"]["seed"] = seed
        source = folder / f"job-{seed}.json"
        source.write_text(json.dumps(graph), encoding="utf-8")
        reference = args.control / f"s{seed}_n40.png"
        check_image(reference, (3328, 4864), graph)
        start = time.perf_counter()
        proc = await asyncio.create_subprocess_exec(
            str(args.exe), "--probe", "--port", "8190", "--workflow", str(source), "--enqueue",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        try:
            output, _ = await asyncio.wait_for(proc.communicate(), timeout=400)
        finally:
            if proc.returncode is None:
                proc.terminate()
                await proc.wait()
        elapsed = time.perf_counter() - start
        (folder / f"client-{seed}.log").write_bytes(output)
        stdout = output.decode(errors="replace")
        ids = re.findall(r"^submitted=([0-9a-f-]{36})\s*$", stdout, re.M)
        require(proc.returncode == 0 and len(ids) == 1 and f"completed={ids[0]} success=true" in stdout,
                f"client failed, inspect client-{seed}.log")
        require("step_presets=20/16/10" in stdout and "result=" in stdout, "missing final image or wrong schedule")
        with urlopen(base + "/history/" + ids[0], timeout=5) as response:
            entry = json.load(response)[ids[0]]
        require(entry["status"]["completed"] and entry["status"]["status_str"] == "success", "history")
        require(entry["prompt"][2] == graph and json.loads(source.read_bytes()) == graph, "mutation")
        files = list((folder / "output").rglob("*.png"))
        require(len(files) == index + 1, "unexpected PNG count")
        saved = max(files, key=lambda p: p.stat().st_mtime_ns)
        require(entry["outputs"]["40"]["images"][0]["filename"] == saved.name, "wrong output")
        digest = check_image(saved, (3328, 4864), graph)
        text = log.read_text(errors="replace")
        section = text.split("got prompt")[-1]
        require("Anima prepared for dynamic VRAM" in text and "Prompt executed in" in section, "missing dispatch")
        face, eye = verify_sampling(section, graph)
        row = dict(seed=seed, cold=index == 0, client_process_s=elapsed, face=face, eye=eye,
                   sha256=digest, pixels=deltas(reference, saved), metadata=True, history=True)
        with (folder / "client.jsonl").open("a") as out:
            print(json.dumps(row), file=out)
        print(seed, face["refined"], eye["refined"], row["pixels"]["changed_channels"], "changed RGB channels",
              flush=True)
        require((face["refined"], eye["refined"]) == (1, 2), "refinement mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("name")
    parser.add_argument("--exe", type=Path, default=Path("target/release/blackwell-native.exe"))
    parser.add_argument("--portable", type=Path, default=Path("F:/ComfyUI_windows_portable"))
    args = parser.parse_args()
    args.exe = args.exe.resolve(strict=True)
    sys.path.insert(0, str(args.repo.resolve(strict=True) / "benchmarks/blackwell"))
    import paired_v2

    args.control = paired_v2.RUNS / "v3/post01/PNG1"
    args.source = paired_v2.RUNS / "dm/fx_base.json"
    args.daily, args.instrument, args.compare = True, False, None
    args.profiles, args.seeds = ["PNG1"], [70300, 70301]
    args.sampler, args.loras = "euler_ancestral", None
    asyncio.run(paired_v2.main(args, client_check=exercise))
