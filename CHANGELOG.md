# Changelog

## v0.1.0 - Blackwell Foundation

Base: ComfyUI v0.48.0 (upstream commit 7569d1c57).

- Add: upscale models run in fp16 + channels_last on CUDA (E1, max diff 1/255).
- Add: Kitchen fused AdaLN in Cosmos/Anima blocks (E1).
- Add: gated residuals use mixed-dtype addcmul (E0).
- Add: shared sin/cos in 3D RoPE (E0).
- Add: `blackwell_profile.bat` with QUALITY and BALANCED.
- Add: benchmark tooling in `benchmarks/blackwell` (per-node timing client, image comparison, UI/CPU/GPU/memory probes).
- Doc: STATUS.md, OVERNIGHT-REPORT.md, rejected experiments.

## 0.1.1
- Add install_blackwell.ps1 (detection, isolated venv, constrained install).
- update_blackwell.ps1 fetches upstream master only.
- Validated install, diagnose and update scripts in a throwaway clone.

## Unreleased (v0.2, blackwell-dev only)
- Add NVFP4 simulator, Anima layer sensitivity sweep (resumable v2), report engine, Pareto selection, per-layer precision policy and Kitchen audit. No behavior change for users.
