"""Start ComfyUI with a recorder on every Anima MLP so activation statistics come from the real workflow (real token counts, all
sampling steps, Detailer crops, LoRAs applied). Statistics go to --out as JSON (rewritten every 20 forwards).
Records per MLP call: block index (call order mod --blocks), batch, tokens, and for the layer1 input and the layer2 input (post GELU):
amax, rms and the 99 / 99.9 / 99.99 percentiles of |x| on a strided sample.
Usage: python calib_server.py --out calib.json [--blocks 28] [-- <main.py args>]
"""
import argparse
import importlib.abc
import importlib.util
import json
import os
import runpy
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--blocks", type=int, default=28)
a, rest = ap.parse_known_args()
rest = [x for x in rest if x != "--"]
root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(root)
sys.path.insert(0, root)
sys.argv = ["main.py", *rest]

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
records, calls = [], [0]


def snap(x):
    import torch
    f = x.detach().reshape(-1)
    s = f[:: max(1, f.numel() // 1_000_000)].abs().float()
    q = torch.quantile(s, torch.tensor([0.99, 0.999, 0.9999], device=s.device))
    return torch.stack([f.abs().amax().float(), f.float().pow(2).mean().sqrt(), *q])


def forward(self, x):
    c = calls[0]
    calls[0] += 1
    s1 = snap(x)
    h = self.activation(self.layer1(x))
    s2 = snap(h)
    records.append((c % a.blocks, c // a.blocks, x.shape[0], x.numel() // x.shape[-1] // x.shape[0], __import__("torch").stack([s1, s2])))
    if c % (a.blocks * 20) == a.blocks * 20 - 1:
        dump()
    return self.layer2(h)


def dump():
    out = [{"block": b, "fwd": f, "batch": n, "tokens": t, "l1": v[0].tolist(), "l2": v[1].tolist()} for b, f, n, t, v in records]
    json.dump({"fields": ["amax", "rms", "p99", "p999", "p9999"], "records": out}, open(a.out, "w"))




class Patcher(importlib.abc.MetaPathFinder):
    # aimdo must initialise before torch/comfy are imported, so predict2 is patched when main.py imports it
    def find_spec(self, name, path, target=None):
        if name != "comfy.ldm.cosmos.predict2":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        orig = spec.loader.exec_module

        def exec_module(mod):
            orig(mod)
            mod.GPT2FeedForward.forward = forward
        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, Patcher())
runpy.run_path(os.path.join(root, "main.py"), run_name="__main__")
