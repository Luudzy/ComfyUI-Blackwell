"""Loopback contract test for the optional sd.cpp adapter. Never starts an inference engine."""
import argparse
import base64
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path
import subprocess
import tempfile
from threading import Thread

from PIL import Image, PngImagePlugin


def probe(exe, source):
    graph = json.loads(source.read_bytes())
    # All data sent to the fixture is synthetic. No personal workflows or paths.
    for key, text in (("3", "low contrast"), ("5", "blue lighthouse at sunset")):
        graph[key]["inputs"]["text"] = text
    for key in ("55", "22"):
        graph[key]["inputs"]["lora_name"] = f"style{key}.safetensors"
    graph["2"]["inputs"]["seed"] = 1234567891
    calls = []
    out = BytesIO()
    tags = PngImagePlugin.PngInfo()
    tags.add_text("parameters", "synthetic sd-server transport test")
    Image.new("RGB", (832, 1216), "#174a72").save(out, format="PNG", pnginfo=tags)
    raw = out.getvalue()
    response = {"images": [base64.b64encode(raw).decode("ascii")]}
    options = {"sd_model_checkpoint": "One obsession_animaV5turbo", "samples_format": "png"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, data):
            buf = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(buf)))
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(buf)

        def do_GET(self):
            assert self.path == "/sdapi/v1/options"
            self.reply(options)

        def do_POST(self):
            assert self.path == "/sdapi/v1/txt2img"
            calls.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            self.reply(response)

    with HTTPServer(("127.0.0.1", 0), Handler) as server, tempfile.TemporaryDirectory() as directory:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        src, dst = Path(directory) / "fixture.json", Path(directory) / "result.png"

        def submit(data, success=False):
            src.write_text(json.dumps(data), encoding="utf-8")
            result = subprocess.run([exe, "--sd-port", str(server.server_port), "--workflow", src, "--probe",
                                     "--enqueue", "--sd-output", dst], capture_output=True, text=True, timeout=10)
            assert (result.returncode == 0) == success, result.stderr
            assert json.loads(src.read_bytes()) == data

        try:
            for key, name, bad in [("2", "seed", 2**63), ("3", "text", "<sd_cpp_extra_args>"),
                                   ("55", "lora_name", "../file"), ("22", "strength_clip", 1),
                                   ("2", "positive", ["44", 0]), ("2", "denoise", 0.9)]:
                trial = deepcopy(graph)
                trial[key]["inputs"][name] = bad
                submit(trial)
            name = options["sd_model_checkpoint"]
            options["sd_model_checkpoint"] = "other"
            submit(graph)
            options["sd_model_checkpoint"] = name
            assert not calls and not dst.exists()
            submit(graph, True)
            assert dst.read_bytes() == raw
            submit(graph)
            assert len(calls) == 1
            data = calls[0]
            assert data["prompt"] == "blue lighthouse at sunset" and data["negative_prompt"] == "low contrast"
            assert data["seed"] == 1234567891 and data["steps"] == 20 and data["cfg_scale"] == 4.5
            assert data["sampler_name"] == "euler_a" and data["scheduler"] == "discrete"
            assert data["lora"] == [{"path": "style55.safetensors", "multiplier": 0.8},
                                    {"path": "style22.safetensors", "multiplier": 1}]
            print("sd.cpp protocol fixture passed, 1 submission, 8 rejections, exact PNG and metadata")
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("graph", type=Path)
    args = parser.parse_args()
    probe(args.exe.resolve(), args.graph)
