# ComfyUI Blackwell Edition

A performance-oriented ComfyUI fork focused on NVIDIA Blackwell consumer GPUs, featuring optimized inference kernels, adaptive execution profiles, reduced inference overhead and measurable end-to-end performance improvements.

> Unofficial. Not affiliated with or endorsed by NVIDIA or the ComfyUI authors. Based on [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) (GPL-3.0, see `LICENSE`). The original README is preserved in [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md). Português: [README.pt-BR.md](README.pt-BR.md).

## Status

v0.1.0 "Blackwell Foundation". The only validated hardware is an **RTX 5060 8 GB (SM120), Windows 11, CUDA 13, torch 2.12.1+cu130**. Other Blackwell GPUs are *expected* to work but are untested.

## What it changes

| Change | Where | Class |
|---|---|---|
| Upscale models run in fp16 + channels_last on CUDA | `comfy_extras/nodes_upscale_model.py` | E1 |
| Comfy Kitchen fused AdaLN in Cosmos/Anima blocks | `comfy/ldm/cosmos/predict2.py` | E1 |
| Gated residuals via mixed-dtype `addcmul` (no casts) | `comfy/ldm/cosmos/predict2.py` | E0 |
| Shared sin/cos in 3D RoPE | `comfy/ldm/cosmos/position_embedding.py` | E0 |
| `--fast fp16_accumulation` (existing flag) in BALANCED | `blackwell_profile.bat` | E2 |
| `--use-ck-attention` (Kitchen INT8 attention, existing flag) in BALANCED | `blackwell_profile.bat` | E2 |

E0 = bit-exact, E1 = numerically equivalent within justified tolerance, E2 = approximate. **BALANCED is not bit-exact.** See [docs/PROFILES.md](docs/PROFILES.md).

## Measured result (one workflow, one GPU)

Anima 832x1216, 30 steps + FaceDetailer + EyeDetailer + 4x upscale + 2 LoRAs, same seeds, warm medians:

| Configuration | Time |
|---|---:|
| Fork before this work | 73.1 s |
| ComfyUI Portable 0.47.0 / torch 2.14.1 | 70.2-70.6 s |
| BALANCED (all changes above) | 43.4-43.9 s |

About 1.6x the Portable on this workflow. **Do not generalize to other models or workflows**; only Anima was measured. Method and raw notes: [docs/PERFORMANCE.md](docs/PERFORMANCE.md), [docs/BENCHMARKING.md](docs/BENCHMARKING.md).

## Quick start (Windows)

```
powershell -ExecutionPolicy Bypass -File diagnose_blackwell.ps1
blackwell_profile.bat BALANCED
```

Profiles: `QUALITY`, `BALANCED` (default). Details in [docs/INSTALLATION.md](docs/INSTALLATION.md).

## Limitations

- Anima is the only measured model. SDXL/Flux were not benchmarked.
- SageAttention 3 (FP4), FP8 matmul and `torch.compile` via Anima Booster were evaluated and rejected so far, see [docs/PERFORMANCE.md](docs/PERFORMANCE.md).
- NVFP4, FP8 end-to-end, CUDA Graphs, EXTREME and LOW VRAM profiles are planned (see [ROADMAP.md](ROADMAP.md)).

## License and credits

GPL-3.0, inherited from ComfyUI. Credit to comfyanonymous and the ComfyUI contributors, and to the authors of Comfy Kitchen and comfy-aimdo.
