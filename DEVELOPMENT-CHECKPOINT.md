# Development checkpoint

Updated: 2026-12-11

## State
- Stable line: tag `blackwell-v0.1.0` "Blackwell Foundation" on `main` (upstream ComfyUI already owns tag `v0.1.0`, which cannot be reused; this deviates from the requested name).
- Dev branch: `blackwell-dev`. Sync branch: `upstream-sync` (= upstream master 7569d1c57). Release branch: `release/0.1`.
- Historical reference kept: `blackwell-real-workflow`, `blackwell`, `experiment/blackwell-*`.
- Remotes: before this session `origin` = https://github.com/Comfy-Org/ComfyUI.git (push+fetch). Renamed to `upstream`. No `origin` yet.

## GitHub
- Account: Luudzy (gh authenticated, fine-grained token). No ComfyUI fork exists.
- NOT created: a GitHub fork of a public repository is always public, and publishing needs explicit user authorization. Local work continues. Needs user decision: create public fork `Luudzy/ComfyUI-Blackwell`, or a private non-fork repo.
- Upstream `.github/workflows` (release, CLA, webhooks) would be inherited by a fork; review/disable before first push.

## Audit (history since upstream 7569d1c57, 13 commits)
- No tokens/keys/personal emails found. One absolute personal path in benchmarks/blackwell/README.md was replaced. Benchmark workflows contain only neutral prompts and model filenames. No model/image files tracked. Largest blobs are upstream's web assets.
- Unit tests: 964 passed, 45 failed; the same 45 fail on clean upstream master in this environment (seedvr2 internals, sensenova, dynamic execution tests).

## Rollback
`git checkout blackwell` (pre-session) or launch without flags (`QUALITY`).

## v0.2 results so far
FP8 R, torch.compile R, NVFP4 naive PTQ: faster (-2 to -5 s) but fidelity lost (E3). Details in docs/PERFORMANCE.md. Derived NVFP4 test checkpoints were deleted (reproducible with make_nvfp4_anima.py).

## Next
v0.2 experiments: FP8 end to end, torch.compile root cause, NVFP4, CUDA Graphs, preview, EXTREME/LOW VRAM.

## 2026-12-11 checkpoint
- Branches: main = v0.1.1 (stable, tag blackwell-v0.1.1); blackwell-dev = v0.2 tooling. Never merge experiments into main.
- Git identity for new commits: Luudzy noreply (repo-local config). Earlier published commits show "Claude Code" and are not rewritten.
- Resume plan after the sweep: validate results, `sensitivity_report.py`, `pareto.py`, pick candidates, test ConvRot/W4A8 via comfy_quant, mixed-precision checkpoint, compare against BALANCED with unseen seeds, adaptive dispatch break-even table.
- Run `layer_sensitivity_v2.py` (checkpointed) for any further sweep.
