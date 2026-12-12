"""Start ComfyUI with synchronised timers around the Impact Pack Detailer stages (detector, SAM, VAE encode/decode, sampling,
whole enhance_detail). Totals per stage go to --out as JSON after every enhance_detail call.
Usage: python profile_server.py --out prof.json -- <main.py args>
"""
import argparse
import functools
import importlib.abc
import importlib.util
import json
import os
import runpy
import sys
import time
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a, rest = ap.parse_known_args()
rest = [x for x in rest if x != "--"]
root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(root)
sys.path.insert(0, root)
sys.argv = ["main.py", *rest]
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
TARGETS = {"impact.core": ["enhance_detail", "vae_encode", "vae_decode", "make_sam_mask", "sam_predict"],
           "impact.impact_sampling": ["ksampler_wrapper"],
           "impact.subcore": ["inference_bbox", "inference_segm"]}
stats = defaultdict(lambda: [0.0, 0])
depth = [0]


def wrap(mod, name):
    fn = getattr(mod, name)

    @functools.wraps(fn)
    def timed(*args, **kw):
        import torch
        torch.cuda.synchronize()
        t = time.perf_counter()
        depth[0] += 1
        try:
            return fn(*args, **kw)
        finally:
            torch.cuda.synchronize()
            depth[0] -= 1
            s = stats[name]
            s[0] += time.perf_counter() - t
            s[1] += 1
            if name == "enhance_detail":
                json.dump({k: {"seconds": round(v[0], 3), "calls": v[1]} for k, v in stats.items()}, open(a.out, "w"), indent=1)
    setattr(mod, name, timed)


class Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in TARGETS:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        orig = spec.loader.exec_module

        def exec_module(mod):
            orig(mod)
            for n in TARGETS[name]:
                if hasattr(mod, n):
                    wrap(mod, n)
        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, Hook())
runpy.run_path(os.path.join(root, "main.py"), run_name="__main__")
