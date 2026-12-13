"""Local integration fixture. Use the backend venv. No real workflow or existing server required."""
import argparse
import json
import os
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


def check(backend, exe, idle=False, extensions=False, cancellation=False):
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
        if extensions:
            extra = base / "extensions.yaml"
            extra.write_text(f"local:\n  custom_nodes: {(backend / 'custom_nodes').as_posix()}\n")
            cmd.extend(["--extra-model-paths-config", str(extra), "--whitelist-custom-nodes",
                        "ANIMA_BOOSTER", "comfyui-impact-pack", "comfyui-impact-subpack",
                        "blackwell_pcache", "blackwell_sage3_exp"])
        if cancellation:
            fixture = base / "custom_nodes" / "blackwell_probe_delay"
            fixture.mkdir()
            (fixture / "__init__.py").write_text(DELAY_NODE)
            if "--whitelist-custom-nodes" not in cmd:
                cmd.append("--whitelist-custom-nodes")
            cmd.append(fixture.name)
        with (base / "backend.log").open("wb") as log:
            server = psutil.Popen(cmd, cwd=tmp, stdout=log, stderr=subprocess.STDOUT,
                                  env=dict(os.environ, CUDA_VISIBLE_DEVICES="", YOLO_CONFIG_DIR=str(base / "yolo")))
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
            if extensions:
                with urlopen(f"http://127.0.0.1:{port}/object_info", timeout=12) as response:
                    catalog = json.load(response)
                print("metadata", sorted(k for k in catalog if k in {"FaceDetailer", "SaveImageAdvanced",
                      "UltralyticsDetectorProvider", "AnimaBoosterLoader", "AnimaTeaCache", "LoraLoader",
                      "ImageUpscaleWithModel"} or "blackwell" in k.lower()), flush=True)
                print("extension import failures", [line.split("/")[-1].split("\\")[-1] for line in
                      (base / "backend.log").read_text(errors="replace").splitlines() if "(IMPORT FAILED)" in line])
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
            for i in range(4):
                if i == 2:
                    path = base / "workflow.json"
                    path.write_text(json.dumps(ui))
                res = subprocess.run([exe, "--port", str(port), "--workflow", path, "--probe", "--enqueue"],
                                     capture_output=True, text=True, timeout=40)
                print(res.stdout, flush=True)
                if res.returncode or "success=true" not in res.stdout or "result=384x256" not in res.stdout or "queue=" not in res.stdout:
                    raise RuntimeError(res.stderr or "Missing client evidence")
                images = sorted((base / "output").glob("*.png"))
                assert len(images) == i + 1
                path = images[-1]
                with Image.open(path) as im:
                    assert im.size == (384, 256) and json.loads(im.info["prompt"]) == graph
                    if i >= 2:
                        assert json.loads(im.info["workflow"]) == ui
                    im.load()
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
    args = parser.parse_args()
    check(args.backend.resolve(), args.exe.resolve(), args.idle, args.extensions, args.cancellation)
