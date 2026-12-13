# Changelog

## Unreleased · blackwell-dev · 2026-12-13

- Added isolated primary-sampler Chebyshev prediction, progressive DCT, a single-frame VAE path and a LoRA-aware W8A8 block probe with CUDA trace checks.
- Verified eye-only SAM reuse and postprocessing against saved full-resolution PNG controls. Added crop and workload reporting, plus a guarded client integration hook.
- Recorded the V4 community audit, numerical limits and development results. All new inference paths remain opt-in.

- Added explicit daily and reference sampling studies, saved-file timing, crop completion checks and synchronized stage attribution.
- Added an isolated TensorRT RRDB probe with optional managed workspace and GPU contention detection. Experimental only.
- Avoided the intermediate int32 tensor when converting CPU images to 8-bit PNG. Compression defaults and metadata rules are unchanged.
- Scoped predictive cache state per sampler and added isolated CPU composition, parallel PNG, text projection and detector-retry experiments.
- Matched regions one to one and tested both PNG widget layouts. No automatic thresholds or sampling changes.
- Native interface work remains on a separate experimental branch. No stable release or installer change.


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
- Add: optional PNG compression level on Save Image (Advanced); level 1 keeps decoded pixels and metadata, 0.44 s vs 1.97 s per 3328x4864 image. Default unchanged. Candidate for the next stable release (not published).
- Add NVFP4 simulator, Anima layer sensitivity sweep (resumable v2), report engine, Pareto selection, per-layer precision policy and Kitchen audit. No behavior change for users.

## 0.1.2
- update_blackwell.ps1: separates origin (this fork) from upstream, reports the latest release tag, refuses to apply over local changes unless -Stash, -FixRemotes for missing remotes.
- Add benchmarks/blackwell/check_publish.py (models, caches, images, secrets, large files) used by CI.

## Unreleased — HyperSpeed V2 experiments

- Fix daily prompt assignment using conditioning links. Mark prior affected reports and recover detector evidence.
- Add isolated V5 paired runs, full-resolution region metrics and a sampler-local experimental cache.
- Add Windows SM120 CUDA Graph and TensorRT block probes. Preserve default inference and stable profiles.
