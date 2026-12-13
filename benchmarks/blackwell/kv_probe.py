"""Cross-attention test using only the first V5 Turbo block's actual weights. CPU only."""
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace

import psutil
from safetensors import safe_open
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from comfy_flags import init_flags  # noqa: E402
init_flags("--cpu", "--use-pytorch-cross-attention")
from comfy.ldm.cosmos.predict2 import Attention  # noqa: E402
from experimental_nodes.blackwell_v2.conditioning_kv import SamplerKV, with_kv  # noqa: E402


class Anima:
    def __init__(self, attn):
        self.layer = attn
        self.current_patcher = SimpleNamespace(patches_uuid="base", current_hooks=None)

    def apply_model(self, x, t, c_crossattn, transformer_options):
        return self.layer(x, context=c_crossattn, transformer_options=transformer_options)


@torch.inference_mode()
def probe(file):
    prefix = "model.diffusion_model.blocks.0.cross_attn."
    layer = Attention(2048, 1024, 16, 128, operations=torch.nn, device="cpu", dtype=torch.float32).eval()
    with safe_open(file, framework="pt", device="cpu") as f:
        weights = {key[len(prefix):]: f.get_tensor(key) for key in f.keys() if key.startswith(prefix)}
    layer.load_state_dict(weights, strict=True)
    model = Anima(layer)
    generator = torch.Generator().manual_seed(94119)
    ctx = torch.randn((1, 512, 1024), generator=generator)
    cache = SamplerKV(64 << 20)
    timings = {"base": [], "kv": []}
    original = Attention.compute_qkv
    Attention.compute_qkv = with_kv(original)
    try:
        for i in range(8):
            x = torch.randn((1, 64, 2048), generator=generator)
            if i == 4:
                ctx[0, 1, 0] += 1
            if i == 6:
                model.current_patcher.patches_uuid = "revised"
            cond = {"c_crossattn": ctx.clone(), "transformer_options": {"uuids": ["p"]}}
            args = {"input": x, "timestep": torch.tensor([8 - i]), "c": cond, "cond_or_uncond": [0]}
            for mode in ("AB" if i % 2 == 0 else "BA"):
                start = perf_counter()
                if mode == "A":
                    reference = model.apply_model(x, args["timestep"], **cond)
                else:
                    output = cache(model.apply_model, args)
                timings["base" if mode == "A" else "kv"].append(round(perf_counter() - start, 6))
            if not torch.equal(reference.view(torch.int32), output.view(torch.int32)):
                raise ValueError("cross attention changed")
    finally:
        Attention.compute_qkv = original
        cache.reset()
    if (cache.hits, cache.misses) != (5, 3):
        raise ValueError(f"unexpected cache behavior {cache.hits} {cache.misses}")
    return dict(torch=torch.__version__, device="cpu", dtype="float32", threads=torch.get_num_threads(),
                seed=94119, context=list(ctx.shape), query=list(x.shape), block=0,
                hits=cache.hits, misses=cache.misses, peak_payload_bytes=cache.peak, bit_exact=True,
                seconds=timings, hit_median_s={k: median(v[i] for i in (1, 2, 3, 5, 7)) for k, v in timings.items()})


if __name__ == "__main__":
    torch.set_num_threads(2)
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    print(json.dumps(probe(sys.argv[1]), indent=2))
