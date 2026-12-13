"""Opt-in V5 benchmark. Reuse the in-process engine, release its context after each full image."""
import logging
import os
from pathlib import Path
import threading
from time import perf_counter
import weakref

import torch
from comfy_api.latest import io

_lock = threading.Lock()
_slot = None


def supported(model, image):
    patcher = model.patcher
    return (tuple(image.shape) == (1, 1216, 832, 3) and model.scale == 4 and model.supports_half
            and patcher.load_device.type == "cuda" and not patcher.patches
            and torch.cuda.get_device_capability(patcher.load_device) == (12, 0)
            and type(model.model).__name__ == "RRDBNet" and not model.model.shuffle_factor)


class Tiles:
    def __init__(self, descriptor, folder):
        self.original = descriptor
        self.folder = folder
        self.patcher = descriptor.patcher
        self.scale = descriptor.scale
        self.supports_half = descriptor.supports_half
        self.run = None
        self.count = 0
        self.built = False
        self.managed = os.environ.get("BLACKWELL_RRDB_STREAM") == "1"
        self.stream = None

    def bind(self, x):
        global _slot
        from rrdb_native import trt_block
        import tensorrt_bindings as trt

        layers = self.original.model.model
        trunk = list(layers[1].sub.children())
        if len(trunk) != 24 or any(type(m).__name__ != "RRDB" for m in trunk[:-1]):
            raise ValueError("expected 23 RRDBs")
        key = (self.patcher.patches_uuid, x.device, trt.__version__, self.managed)
        if _slot is None or _slot[0]() is not self.original or _slot[1] != key:
            _slot = None
            with torch.autocast("cuda", enabled=False):
                sample = x.new_empty((1, 64, 512, 512), dtype=torch.float16)
                fast, resources, info = trt_block(trt, trunk[:-1], sample, self.folder, 2, dynamic=True, managed=self.managed)
            _slot = (weakref.ref(self.original), key, fast, resources)
            self.built = True
            logging.info("Blackwell RRDB compiled in %.3f s, context %d bytes", info["build_s"], info["context_bytes"])
        self.run = _slot[2]
        if self.managed:
            self.stream = torch.cuda.Stream(device=x.device)
        self.head, self.tail, self.post = layers[0], trunk[-1], layers[2:]

    def __call__(self, x):
        if self.run is None:
            self.bind(x)
        self.count += 1
        if self.stream is None:
            return self.compute(x)
        caller = torch.cuda.current_stream(x.device)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            x.record_stream(self.stream)
            output = self.compute(x)
        caller.wait_stream(self.stream)
        output.record_stream(caller)
        return output

    def compute(self, x):
        h = self.head(x)
        return self.post(h + self.tail(self.run(h))).clamp_(0, 1)

    def release(self):
        if self.run is not None:
            with torch.cuda.stream(self.stream):
                self.run.release()


class BlackwellTrtUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="BlackwellTrtUpscale", display_name="AnimeSharp TensorRT (E3)",
                         category="blackwell/experimental", is_experimental=True,
                         inputs=[io.UpscaleModel.Input("upscale_model"), io.Image.Input("image")],
                         outputs=[io.Image.Output()])

    @classmethod
    def execute(cls, upscale_model, image):
        from nodes import NODE_CLASS_MAPPINGS
        standard = NODE_CLASS_MAPPINGS["ImageUpscaleWithModel"].execute
        folder = os.environ.get("BLACKWELL_RRDB_PROBE")
        if not folder or not supported(upscale_model, image):
            logging.warning("Blackwell RRDB fallback: unsupported model or input")
            return standard(upscale_model, image)
        with _lock:
            tiles = Tiles(upscale_model, Path(folder))
            try:
                start = perf_counter()
                output = standard(tiles, image)
                logging.info("Blackwell RRDB managed=%d setup_s=%.6f dispatch_s=%.6f",
                             tiles.managed, tiles.run.setup_s, perf_counter() - start)
                logging.info("Blackwell RRDB tiles=%d built=%d", tiles.count, tiles.built)
                return output
            except (ValueError, ImportError, RuntimeError, AttributeError, TypeError) as exc:
                logging.warning("Blackwell RRDB fallback: %s", exc)
            finally:
                then = perf_counter()
                tiles.release()
                logging.info("Blackwell RRDB release_s=%.6f", perf_counter()-then)
            return standard(upscale_model, image)
