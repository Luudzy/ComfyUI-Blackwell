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
import threading
import gc
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a, rest = ap.parse_known_args()
rest = [x for x in rest if x != "--"]
root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
a.out = os.path.abspath(a.out)
sys.path.insert(0, root)
sys.argv = ["main.py", *rest]
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
TARGETS = {"impact.core": ["enhance_detail", "vae_encode", "vae_decode", "make_sam_mask", "sam_predict"],
           "impact.impact_sampling": ["ksampler_wrapper"],
           "impact.utils": ["tensor_paste", "tensor_resize", "combine_masks", "combine_masks2"],
           "comfy.sd": ["VAE.encode", "VAE.decode", "CLIP.encode_from_tokens_scheduled"],
           "comfy.samplers": ["CFGGuider.sample", "KSAMPLER.sample"],
           "comfy.utils": ["tiled_scale"],
           "impact.subcore": ["inference_bbox", "inference_segm"]}
stats = defaultdict(lambda: [0.0, 0])
local = threading.local()
gc_time = 0.0
events = a.out + ".jsonl"


def collect(phase, _info):
    global gc_time
    if phase == "start":
        local.gc_start = time.perf_counter()
    elif hasattr(local, "gc_start"):
        gc_time += time.perf_counter() - local.gc_start


gc.callbacks.append(collect)


def wrap(mod, name):
    target = mod
    for attr in name.split(".")[:-1]:
        target = getattr(target, attr, None)
    field = name.split(".")[-1]
    fn = getattr(target, field, None)
    if not callable(fn) or getattr(fn, "_blackwell_profiled", False):
        return

    @functools.wraps(fn)
    def timed(*args, **kw):
        import torch
        if name in ("CFGGuider.sample", "VAE.decode"):
            for key, loaded in list(sys.modules.items()):
                if key.endswith("nodes_images"):
                    wrap(loaded, "_encode_image")
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        t = time.perf_counter()
        stack = local.__dict__.setdefault("stack", [])
        stack.append([name, 0.0])
        try:
            return fn(*args, **kw)
        finally:
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t
            _, children = stack.pop()
            if stack:
                stack[-1][1] += elapsed
            with open(events, "a") as f:
                print(json.dumps(dict(op=name, seconds=elapsed, exclusive=elapsed-children,
                                      parent=stack[-1][0] if stack else None, start=t, gc_total=gc_time)), file=f)
            s = stats[name]
            s[0] += elapsed
            s[1] += 1
            if name in ("enhance_detail", "tiled_scale", "_encode_image"):
                with open(a.out, "w") as f:
                    json.dump({k: {"seconds": round(v[0], 3), "calls": v[1]} for k, v in stats.items()}, f, indent=1)
    timed._blackwell_profiled = True
    setattr(target, field, timed)


class Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.endswith(".modules.subcore"):
            TARGETS[name] = ["inference_bbox", "inference_segm"]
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
                wrap(mod, n)
        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, Hook())
runpy.run_path(os.path.join(root, "main.py"), run_name="__main__")
