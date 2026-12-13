"""Local integration fixture. Use the backend venv. No real workflow or existing server required."""
import argparse
import json
import os
import math
import re
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen

from PIL import Image
import psutil


def verify_cancel(exe, base, port):
    # An output node with a bounded, interruptible wait exists only in this temporary CPU server.
    doc = base / "cancel.json"
    doc.write_text(json.dumps({"delay": {"class_type": "BlackwellProbeDelay", "inputs": {"milliseconds": 3000}}}))
    args = [exe, "--port", str(port), "--workflow", doc, "--probe", "--enqueue", "--cancel"]
    first = subprocess.run(args, capture_output=True, text=True, timeout=12)
    if first.returncode or "cancel=acknowledged" not in first.stdout or "success=false" not in first.stdout:
        raise RuntimeError(first.stdout + first.stderr)
    job = first.stdout.split("submitted=")[1].splitlines()[0]
    with urlopen(f"http://127.0.0.1:{port}/queue", timeout=3) as response:
        queue = json.load(response)
    assert not any(j[1] == job for items in queue.values() for j in items)
    with urlopen(f"http://127.0.0.1:{port}/history/{job}", timeout=3) as response:
        history = json.load(response)
    assert not history.get(job, {}).get("status", {}).get("completed", False)
    print("Live targeted cancellation verified", "running" if job in history else "pending")
    # Keep an independently identified job running to verify that removing a queued
    # request cannot interrupt someone else's job.
    endpoint = f"http://127.0.0.1:{port}"
    blocker = {"prompt": {"b": {"class_type": "BlackwellProbeDelay", "inputs": {"milliseconds": 2200}}}}
    req = Request(endpoint + "/prompt", data=json.dumps(blocker).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=3) as response:
        other = json.load(response)["prompt_id"]
    for _ in range(50):
        with urlopen(endpoint + "/queue", timeout=3) as response:
            if any(j[1] == other for j in json.load(response)["queue_running"]):
                break
        time.sleep(0.02)
    else:
        raise RuntimeError("Waiting job did not start")
    second = subprocess.run(args, capture_output=True, text=True, timeout=10)
    if second.returncode or "cancel=acknowledged" not in second.stdout:
        raise RuntimeError(second.stdout + second.stderr)
    pending = second.stdout.split("submitted=")[1].splitlines()[0]
    with urlopen(endpoint + "/queue", timeout=3) as response:
        queue = json.load(response)
    assert any(j[1] == other for j in queue["queue_running"])
    assert not any(j[1] == pending for items in queue.values() for j in items)
    for _ in range(100):
        with urlopen(endpoint + "/history/" + other, timeout=3) as response:
            done = json.load(response)
        if other in done:
            assert done[other]["status"]["completed"]
            print("Live queued cancellation preserved unrelated running job")
            break
        time.sleep(0.05)
    else:
        raise RuntimeError("Independent job did not complete")


DELAY_NODE = """import time
import comfy.model_management as mm

class ProbeDelay:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"milliseconds": ("INT", {"default": 500, "min": 0, "max": 3000})}}

    OUTPUT_NODE = True
    RETURN_TYPES = ()
    FUNCTION = "execute"

    def execute(self, milliseconds):
        for _ in range(min(milliseconds, 3000) // 10):
            mm.throw_exception_if_processing_interrupted()
            time.sleep(0.01)
        return ()

NODE_CLASS_MAPPINGS = {"BlackwellProbeDelay": ProbeDelay}
"""


def verify_fixture(exe, base, port, fixture):
    # Reconstruct a UI fixture from the known benchmark schema. No model execution.
    api = json.loads(fixture.read_bytes())
    ui = {"nodes": [], "links": [], "version": 0.4}
    for i, (key, node) in enumerate(reversed(api.items())):
        inputs, values = [], []
        for name, v in node["inputs"].items():
            if isinstance(v, list):
                link = len(ui["links"]) + 1
                ui["links"].append([link, v[0], v[1], key, len(inputs), "*"])
                inputs.append({"name": name, "link": link})
            elif name == "format.compression_level":
                values.insert(-1, v)
            else:
                values.append(v)
                if name == "seed":
                    values.append("fixed")
        ui["nodes"].append({"id": key, "type": node["class_type"], "inputs": inputs,
                            "pos": [i * 250, 100], "widgets_values": values})
    src, dst = base / "benchmark.json", base / "compiled.json"
    src.write_text(json.dumps(ui))
    probe = subprocess.run([exe, "--port", str(port), "--workflow", src, "--probe", "--export-api", dst],
                           capture_output=True, text=True, timeout=40)
    if probe.returncode:
        raise RuntimeError(probe.stderr or "Failed to compile benchmark")
    if {v["class_type"] for v in api.values()} >= {"KSampler", "FaceDetailer"}:
        if "step_presets=" not in probe.stdout:
            raise RuntimeError("Benchmark schedule was not recognized")
    compiled = json.loads(dst.read_bytes())
    if compiled != api:
        raise ValueError(f"Changed benchmark nodes {[k for k, v in api.items() if compiled.get(k) != v]}")
    print(f"Equal synthetic benchmark graph, {len(api)} nodes, reversed node order, no generation")
    dst.unlink()
    k = next((k for k, n in api.items() if n["class_type"] == "KSampler"), None)
    if k is not None:
        edit = [exe, "--port", str(port), "--workflow", src, "--probe", "--export-api", dst,
                "--set-input", k, "seed", str(2**63 + 17), "--set-input", k, "cfg", "4.125"]
        subprocess.run(edit, capture_output=True, timeout=40, check=True)
        api[k]["inputs"].update(seed=2**63 + 17, cfg=4.125)
        assert json.loads(dst.read_bytes()) == api
        dst.unlink()
        print("Verified seed > 2^63 and CFG edits on synthetic benchmark")
    src.unlink()


def soak_client(exe, base, port, graph):
    count = 64
    graph["first"]["inputs"].update(width=1024, height=768)
    path = base / "soak.json"
    path.write_text(json.dumps(graph))
    samples = []
    start = time.perf_counter()
    with (base / "soak.log").open("wb") as log:
        client = psutil.Popen([exe, "--port", str(port), "--workflow", path, "--probe", "--enqueue",
                               "--repeat", str(count)], stdout=log, stderr=subprocess.STDOUT)
        try:
            while client.poll() is None:
                now = time.perf_counter() - start
                if now > 180 or psutil.virtual_memory().available < 3 << 30:
                    raise RuntimeError("soak limit")
                try:
                    mem = client.memory_full_info()
                    cpu = client.cpu_times()
                    samples.append([round(now, 4), mem.private, mem.uss, mem.rss, round(cpu.user + cpu.system, 5)])
                except psutil.NoSuchProcess:
                    break
                time.sleep(0.05)
            client.wait(timeout=3)
        finally:
            if client.poll() is None:
                client.terminate()
                client.wait(timeout=5)
    elapsed = time.perf_counter() - start
    output = (base / "soak.log").read_text(errors="replace")
    sent = re.findall(r"submitted=(\S+)", output)
    done = re.findall(r"completed=(\S+) success=true", output)
    times = list(map(int, re.findall(r"result=1024x768 ready_us=(\d+)", output)))
    if client.returncode or not (len(sent) == len(set(sent)) == len(times) == count and sent == done):
        raise RuntimeError(output[-500:])
    files = list((base / "output").glob("*.png"))
    if len(files) != count or len(samples) < 10:
        raise RuntimeError("missing files or process samples")
    for file in files:
        with Image.open(file) as im:
            if im.size != (1024, 768) or json.loads(im.info["prompt"]) != graph:
                raise ValueError("invalid saved image")
            im.verify()
    steady = sorted(times[1:])
    print(json.dumps(dict(client="debug, headless", backend="CPU cache-none", jobs=count, size=[1024, 768],
                          elapsed_s=round(elapsed, 3), ready_us=times, first_us=times[0],
                          warm_us={p: steady[math.ceil(len(steady)*p/100)-1] for p in (50, 95, 99)},
                          sample_keys=["elapsed_s", "private_bytes", "uss_bytes", "rss_bytes", "cpu_s"],
                          peak_private=max(row[1] for row in samples), peak_uss=max(row[2] for row in samples),
                          peak_rss=max(row[3] for row in samples), last_cpu_s=samples[-1][-1],
                          samples=samples), indent=2))


def check(backend, exe, idle=False, extensions=False, cancellation=False, fixtures=(), parallel_png=False, soak=False):
    with socket.socket() as test:
        test.bind(("127.0.0.1", 0))
        port = test.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="blackwell-ui-") as tmp:
        base = Path(tmp)
        (base / "user").mkdir()
        (base / "custom_nodes").mkdir()
        graph = {"first": {"class_type": "EmptyImage", "inputs": {"width": 384, "height": 256,
                  "batch_size": 1, "color": 1661563}}, "save": {"class_type": "SaveImage",
                  "inputs": {"images": ["first", 0], "filename_prefix": "NativeProbe"}}}
        path = base / "api.json"
        path.write_text(json.dumps(graph))
        cmd = [sys.executable, "-B", "-u", str(backend / "main.py"), "--cpu", "--cache-none", "--offline", "--disable-all-custom-nodes",
               "--disable-auto-launch", "--listen", "127.0.0.1", "--port", str(port), "--base-directory", tmp,
               "--user-directory", str(base / "user")]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        if extensions:
            extra = base / "extensions.yaml"
            extra.write_text(f"local:\n  custom_nodes: {(backend / 'custom_nodes').as_posix()}\n")
            cmd.extend(["--extra-model-paths-config", str(extra), "--whitelist-custom-nodes",
                        "ANIMA_BOOSTER", "comfyui-impact-pack", "comfyui-impact-subpack",
                        "blackwell_pcache", "blackwell_sage3_exp"])
        if parallel_png:
            if not extensions:
                raise ValueError("The benchmark extension needs --extensions")
            tools = backend / "benchmarks" / "blackwell"
            with extra.open("a") as file:
                file.write(f"experimental:\n  custom_nodes: {(tools / 'experimental_nodes').as_posix()}\n")
            env.update(PYTHONPATH=str(tools), BLACKWELL_PNG_PROBE="4")
            cmd.append("blackwell_v2")
        if cancellation:
            fixture = base / "custom_nodes" / "blackwell_probe_delay"
            fixture.mkdir()
            (fixture / "__init__.py").write_text(DELAY_NODE)
            if "--whitelist-custom-nodes" not in cmd:
                cmd.append("--whitelist-custom-nodes")
            cmd.append(fixture.name)
        with (base / "backend.log").open("wb") as log:
            server = psutil.Popen(cmd, cwd=tmp, stdout=log, stderr=subprocess.STDOUT,
                                  env=dict(env, CUDA_VISIBLE_DEVICES="", YOLO_CONFIG_DIR=str(base / "yolo")))
        try:
            for _ in range(100):
                if server.poll() is not None:
                    raise RuntimeError((base / "backend.log").read_text(errors="replace")[-1200:])
                try:
                    with urlopen(f"http://127.0.0.1:{port}/system_stats", timeout=1):
                        break
                except OSError:
                    time.sleep(0.5)
            else:
                raise TimeoutError("No local server")
            if soak:
                soak_client(exe, base, port, graph)
                return
            if extensions:
                with urlopen(f"http://127.0.0.1:{port}/object_info", timeout=12) as response:
                    catalog = json.load(response)
                print("metadata", sorted(k for k in catalog if k in {"FaceDetailer", "SaveImageAdvanced",
                      "UltralyticsDetectorProvider", "AnimaBoosterLoader", "AnimaTeaCache", "LoraLoader",
                      "ImageUpscaleWithModel"} or "blackwell" in k.lower()), flush=True)
                print("extension import failures", [line.split("/")[-1].split("\\")[-1] for line in
                      (base / "backend.log").read_text(errors="replace").splitlines() if "(IMPORT FAILED)" in line])
            for fixture in fixtures:
                verify_fixture(exe, base, port, fixture)
            if idle:
                subprocess.run(["pwsh", "-NoProfile", "-File", str(Path(__file__).with_name("idle.ps1")),
                                "-Port", str(port), "-Scratch", str(base), "-Backend", str(backend),
                                "-Native", str(exe)], timeout=180, check=True)
                return
            if cancellation:
                verify_cancel(exe, base, port)
            default = backend / "default_workflow.json"
            probe = subprocess.run([exe, "--port", str(port), "--workflow", default, "--probe"],
                                   capture_output=True, text=True, timeout=40)
            if probe.returncode or "compiled=10" not in probe.stdout:
                raise RuntimeError(probe.stderr or probe.stdout or "Default workflow was not converted")
            print("Default UI fixture converted against actual catalog (no submission)")
            ui = {"version": 0.4, "nodes": [
                {"id": "save", "type": "SaveImage", "mode": 0, "pos": [800, 20],
                 "widgets_values": ["NativeProbe"], "inputs": [{"name": "images", "link": 2}]},
                {"id": "wire", "type": "Reroute", "inputs": [{"link": 91}], "pos": [500, 10]},
                {"id": "first", "type": "EmptyImage", "pos": [10, 10],
                 "widgets_values": [384, 256, 1, 1661563], "inputs": []}],
                "groups": [], "links": [[2, "wire", 0, "save", 0, "IMAGE"],
                                        [91, "first", 0, "wire", 0, "IMAGE"]],
                "extra": {"test-extension": {"preserve": [False, 77, "unknown"]}}}
            for i in range(8):
                if i == 2:
                    path = base / "workflow.json"
                    path.write_text(json.dumps(ui))
                if i in (4, 6):
                    opts = ["NativeProbe", "png", "8-bit", "sRGB"]
                    if i == 6:
                        opts.append(1)
                    ui["nodes"][0].update(type="SaveImageAdvanced", widgets_values=[*opts, "auto"])
                    graph["save"] = {"class_type": "SaveImageAdvanced", "inputs": {
                        "images": ["first", 0], "filename_prefix": "NativeProbe", "format": "png",
                        "format.bit_depth": "8-bit", "format.input_color_space": "sRGB", "format.channels": "auto"}}
                    if i == 6:
                        graph["save"]["inputs"]["format.compression_level"] = 1
                    path = base / f"advanced{i}.json"
                    path.write_text(json.dumps(ui))
                edits = []
                if i in (2, 3, 7):
                    color = 0x13579A + i
                    edits = ["--set-input", "first", "color", str(color)]
                    ui["nodes"][2]["widgets_values"][3] = graph["first"]["inputs"]["color"] = color
                res = subprocess.run([exe, "--port", str(port), "--workflow", path, "--probe", "--enqueue", *edits],
                                     capture_output=True, text=True, timeout=40)
                print(res.stdout, flush=True)
                if res.returncode or "success=true" not in res.stdout or "result=384x256" not in res.stdout or "queue=" not in res.stdout:
                    raise RuntimeError(res.stderr or "Missing client evidence")
                images = sorted((base / "output").glob("*.png"), key=lambda p: p.stat().st_mtime_ns)
                assert len(images) == i + 1
                path = images[-1]
                with Image.open(path) as im:
                    assert im.size == (384, 256) and json.loads(im.info["prompt"]) == graph
                    if i >= 2:
                        assert json.loads(im.info["workflow"]) == ui
                    im.load()
                    if i >= 2:
                        assert im.convert("RGB").getpixel((0, 0)) == tuple(graph["first"]["inputs"]["color"].to_bytes(3, "big"))
            print("Verified synchronized edits from UI and PNG, metadata and rendered pixels")
            if parallel_png:
                lines = (base / "backend.log").read_text(errors="replace")
                if lines.count("Blackwell PNG stripes=4 size=384x256") != 2 or "Blackwell PNG fallback" in lines:
                    raise RuntimeError("Missing parallel encoder dispatch")
                print("Verified two parallel PNG saves and six unmodified saves")
            print("API and UI -> backend -> PNG -> client -> backend verified")
        finally:
            if server.poll() is None:
                children = server.children(recursive=True)
                for child in reversed(children):
                    if child.is_running():
                        child.terminate()
                psutil.wait_procs(children, timeout=5)
                if server.poll() is None:
                    server.terminate()
                server.wait(timeout=10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", type=Path)
    parser.add_argument("--exe", type=Path, default=Path("target/debug/blackwell-native.exe"))
    parser.add_argument("--idle", action="store_true")
    parser.add_argument("--extensions", action="store_true")
    parser.add_argument("--cancellation", action="store_true")
    parser.add_argument("--fixture", type=Path, action="append", default=[])
    parser.add_argument("--parallel-png", action="store_true")
    parser.add_argument("--soak", action="store_true")
    args = parser.parse_args()
    check(args.backend.resolve(), args.exe.resolve(), args.idle, args.extensions, args.cancellation, args.fixture, args.parallel_png, args.soak)
