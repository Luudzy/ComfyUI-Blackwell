"""Isolated C++ tile blend experiment. Build locally from the adjacent source for this CPU."""
import ctypes
import hashlib
import json
import logging
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[2]


def build(folder):
    source = Path(__file__).with_suffix(".cpp").resolve()
    compiler = shutil.which("clang++")
    if not compiler:
        raise RuntimeError("clang++ required for the CPU blend experiment")
    dll = Path(folder).resolve() / "rrdb_blend.dll"
    if dll.exists():
        raise FileExistsError(dll)
    args = ["-std=c++17", "-O3", "-ffp-contract=off", "-march=native", "-fuse-ld=lld", "-shared"]
    subprocess.run([compiler, *args, str(source), "-o", str(dll)], cwd=folder, check=True)
    lib = ctypes.CDLL(str(dll))
    kernel = lib.blend_tile
    kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    kernel.restype = ctypes.c_int
    return kernel, dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), flags=args,
                        compiler=subprocess.check_output([compiler, "--version"], text=True).splitlines()[0])


def compose(kernel, tiles, pbar=None):
    out = torch.empty((1, 3, 4864, 3328), dtype=torch.float32, device="cpu")
    i = -1
    for i, tile in enumerate(tiles):
        if tile.ndim != 4 or tile.shape[:2] != (1, 3) or tile.dtype != torch.float32 or tile.layout != torch.strided:
            raise ValueError("expected a float32 RGB tile")
        if i >= 6 or tile.shape[2:] != (1024 if i >= 4 else 2048, 1408 if i % 2 else 2048):
            raise ValueError("unexpected tile shape")
        cpu = tile.to(device="cpu", memory_format=torch.channels_last).resolve_neg()
        if not cpu.is_contiguous(memory_format=torch.channels_last):
            raise ValueError("tile layout")
        if not kernel(out.data_ptr(), cpu.data_ptr(), i, *cpu.shape[-2:]):
            raise ValueError("unexpected tile shape")
        if pbar is not None:
            pbar.update(1)
        del cpu, tile
    if i != 5:
        raise ValueError("incomplete upscale")
    return out


def native_scale(kernel, samples, function, pbar=None):
    tiles = (function(samples[:, :, y:y+512, x:x+512]) for y in (0, 480, 960) for x in (0, 480))
    result = compose(kernel, tiles, pbar)
    logging.info("Blackwell blend tiles=6 size=3328x4864")
    return result


def wrap_scale(kernel, original):
    def scale(samples, function, tile_x=64, tile_y=64, overlap=8, upscale_amount=4,
              out_channels=3, output_device="cpu", pbar=None):
        if (samples.shape == (1, 3, 1216, 832) and tile_x == tile_y == 512 and overlap == 32
                and upscale_amount == 4 and out_channels == 3 and torch.device(output_device).type == "cpu"
                and getattr(function, "__name__", None) == "upscale_tile"
                and torch.get_default_dtype() == torch.float32):
            return native_scale(kernel, samples, function, pbar)
        return original(samples, function, tile_x=tile_x, tile_y=tile_y, overlap=overlap,
                        upscale_amount=upscale_amount, out_channels=out_channels, output_device=output_device, pbar=pbar)
    return scale


def install():
    import comfy.utils
    folder = Path.cwd().resolve()
    if not folder.is_relative_to((ROOT / ".blackwell-runs" / "v3").resolve()):
        raise RuntimeError("only allowed inside the isolated V3 measurement directory")
    start = perf_counter()
    kernel, info = build(folder)
    info["startup_s"] = perf_counter() - start
    (folder / "blend.json").write_text(json.dumps(info))
    comfy.utils.tiled_scale = wrap_scale(kernel, comfy.utils.tiled_scale)


@torch.inference_mode()
def screen(kernel, layout):
    import comfy.utils

    source = torch.zeros((1, 3, 1216, 832))
    generator = torch.Generator().manual_seed(78613)
    tiles = []
    for h in (2048, 2048, 1024):
        for w in (2048, 1408):
            tile = torch.rand((1, h, w, 3), generator=generator).movedim(-1, 1)
            tiles.append(tile.contiguous() if layout == "nchw" else tile)
    timings = {"torch": [], "cpp": []}
    expected = None
    for order in ("AB", "BA", "BA", "AB", "AB", "BA"):
        for k in order:
            it = iter(tiles)

            def model(part):
                t = next(it)
                assert t.shape[2:] == tuple(4 * d for d in part.shape[2:])
                return t

            start = perf_counter()
            if k == "A":
                out = comfy.utils.tiled_scale(source, model, 512, 512, 32, 4)
            else:
                out = native_scale(kernel, source, model)
            elapsed = perf_counter() - start
            timings["torch" if k == "A" else "cpp"].append(round(elapsed, 6))
            if expected is None:
                expected = out
            elif not torch.equal(out.view(torch.int32), expected.view(torch.int32)):
                raise ValueError(f"mismatch on {layout}, max={float((out - expected).abs().max())}")
            del out
    return dict(layout=layout, bit_exact=True, channels=expected.numel(), seconds=timings,
                median_s={k: median(v[1:]) for k, v in timings.items()})


if __name__ == "__main__":
    import psutil
    sys.path.insert(0, str(ROOT))
    from comfy_flags import init_flags
    init_flags("--cpu")
    if psutil.virtual_memory().available < 4 << 30 or shutil.disk_usage(ROOT).free < 3 << 30:
        raise RuntimeError("memory or disk low")
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(2)
    folder = tempfile.mkdtemp(prefix="blend-", dir=ROOT / ".blackwell-runs")
    kernel, desc = build(folder)
    cases = [screen(kernel, fmt) for fmt in ("channels_last", "nchw")]
    print(json.dumps(dict(build=desc, torch=torch.__version__, threads=2, cases=cases), indent=2))
