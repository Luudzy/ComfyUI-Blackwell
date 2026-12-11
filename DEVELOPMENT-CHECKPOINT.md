# Development checkpoint

Updated: 2026-12-11

## State
- Stable line: v0.1.0 "Blackwell Foundation" (tag on `main`, built from `blackwell-real-workflow`).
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

## Next
v0.2 experiments: FP8 end to end, torch.compile root cause, NVFP4, CUDA Graphs, preview, EXTREME/LOW VRAM.
