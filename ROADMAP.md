# Roadmap

## v0.2.0 - Blackwell Extreme (experimental)
Targets are goals, not guarantees. Baseline 43.4-43.9 s on the reference Anima workflow.

- FP8 end-to-end (E4M3/E5M2) on full workflow, paired against BF16/FP16.
- NVFP4 on SM120: separate storage vs. dequant vs. native GEMM; selective layers.
- Selective torch.compile (find root cause of the shape error seen with Anima Booster).
- Selective CUDA Graphs.
- Preview engine (only if the 13 MB PNG preview is confirmed as a UI bottleneck).
- EXTREME and LOW VRAM profiles, only after the components above are validated.
- Other models (SDXL/Illustrious/Flux) benchmarks.
- Upstream sync routine, see docs/UPSTREAM-SYNC.md.
