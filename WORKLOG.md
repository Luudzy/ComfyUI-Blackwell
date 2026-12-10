# Work log

## 2026-12-10

- Queried the Ludy vault, checked existing model files and indexed the new
  project's notes after writing them.
- Cloned official upstream, marked its commit and created a baseline worktree.
  Fork installation and output live on D:. Source models are referenced on F:.
- Added repeatable API workflow execution, CUDA Events, Windows DXGI memory
  measurements, NVML telemetry and pixel comparison.
- Profiled offered models on the RTX 5060 and validated exact RoPE reuse.
  It shipped as commit 7d7d81249.
- Paired Anima block prefetch comparisons included 768², 1024² and LoRA.
  The candidate produced equal decoded pixels. Experiment commit 04b65bf30
  retains the gated code following the repeat and PCIe analysis.
- Measured PCIe copy rates, VAE encode/decode, BF16 GEMM, SDPA and a native
  SM120 launch. The ER-SDE transfer experiment did not deliver a measurable
  warm-runtime improvement. Saved raw traces, reports and experiment branches.
