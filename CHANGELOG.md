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

## 0.1.2 (prepared, not released)
- update_blackwell.ps1: separates origin (this fork) from upstream, reports the latest release tag, refuses to apply over local changes unless -Stash, -FixRemotes adds a missing remote.
- Add benchmarks/blackwell/check_publish.py (models, caches, images, secrets, large files), run by CI.
- docs: updating and recovery instructions.
