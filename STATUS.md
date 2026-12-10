# ComfyUI Blackwell Edition

## 2026-12-10 checkpoint

- Windows RTX 5060 SM120, 8,151 MiB WDDM. Measured PCIe 3.0 ×8 bandwidth was
  6.66 GB/s host to device and 7.15 GB/s device to host with pinned buffers.
- Official upstream is 7569d1c5784e256e2c2b57a1d8aad0adc380bd37. The
  blackwell-upstream-2026-12-10 tag identifies the separate baseline worktree.
- The blackwell branch includes the benchmark harness and exact 3D RoPE change.
  The changed operation was 10–23% faster across the tested SM120 shapes.
- Anima 768², Anima 1024², Anima with LoRA, Anima with VAE roundtrip and NoobAI-XL
  rendered locally. The compared renders had equal decoded pixels by seed.
- Block prefetch remains on experiment/blackwell-anima-prefetch. Warm 768²
  timings matched upstream in the repeat. The 1024² pair was faster with
  higher local WDDM usage. ER-SDE and global BLAS changes stayed experimental.
- Upstream memory, offload and VAE tests passed with 74 passed and 1 skipped.
  Normal fork startup and a native CUDA SM120 launch were also verified.
- The next hardware investigation is targeted BF16 GEMM dispatch with matched
  outputs. Adaptive VRAM budgets, precision profiles, custom node integration,
  Detailers, Qwen Image and FLUX still need dedicated coverage.

See [benchmark usage](benchmarks/blackwell/README.md). The corresponding Ludy
vault area contains the source audit, report locations and staged roadmap.
