"""Local integration fixture. Use the backend venv. No real workflow or existing server required."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

from PIL import Image
import psutil


def check(backend, exe):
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
        with (base / "backend.log").open("wb") as log:
            server = psutil.Popen(cmd, cwd=tmp, stdout=log, stderr=subprocess.STDOUT)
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
            for i in range(2):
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
                    im.load()
            print("API -> backend -> PNG -> client -> backend verified")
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
    args = parser.parse_args()
    check(args.backend.resolve(), args.exe.resolve())
