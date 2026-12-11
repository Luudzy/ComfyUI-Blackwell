"""Refuse to publish models, caches, images, private paths or secrets by accident.

  python check_publish.py            check every tracked file (CI)
  python check_publish.py --staged   check only files added or modified in the index (pre-commit hook)
Images are allowed only if listed in image_allowlist.txt (upstream assets that were already tracked).
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FORBIDDEN_EXT = re.compile(r"\.(safetensors|ckpt|pt|pth|gguf|onnx|npy|npz|bin|pkl|pickle)$", re.I)
IMAGE_EXT = re.compile(r"\.(png|jpe?g|webp|gif|bmp|tiff?|avif)$", re.I)
FORBIDDEN_DIR = re.compile(r"^(user/|output/(?!_))")
LARGE_OK = re.compile(r"^comfy/text_encoders/[^/]+/[^/]+\.json$")
SECRET = re.compile(rb"github_pat_[A-Za-z0-9_]{20,}|ghp_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{32,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----")
MAX_BYTES = 5 * 2**20


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.splitlines()


def main():
    staged = "--staged" in sys.argv
    files = git("diff", "--cached", "--name-only", "--diff-filter=AM") if staged else git("ls-files")
    allow = set(open(os.path.join(HERE, "image_allowlist.txt")).read().split())
    problems = []
    for p in files:
        if not os.path.isfile(p):
            continue
        if FORBIDDEN_EXT.search(p):
            problems.append((p, "model, tensor or cache file"))
        elif IMAGE_EXT.search(p) and p not in allow:
            problems.append((p, "image not in image_allowlist.txt"))
        elif FORBIDDEN_DIR.match(p):
            problems.append((p, "user or output directory"))
        elif os.path.getsize(p) > MAX_BYTES and not LARGE_OK.match(p):
            problems.append((p, "larger than 5 MiB"))
        elif p != "benchmarks/blackwell/check_publish.py" and SECRET.search(open(p, "rb").read()):
            problems.append((p, "looks like a secret"))
    for p, why in problems:
        print(f"BLOCKED {p}: {why}")
    sys.exit(1 if problems else 0)


main()
