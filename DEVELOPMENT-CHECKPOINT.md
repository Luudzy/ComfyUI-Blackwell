# Development checkpoint

Updated 2026-12-13

## Active work

The engine branch is blackwell-dev. Stable main and blackwell-v0.1.2 remain at 26f92c374. The native UI lives on [experimental/native-ui-rust](https://github.com/Luudzy/ComfyUI-Blackwell/tree/experimental/native-ui-rust), separate from the backend checkout. Its status document is NATIVE-UI-STATUS.md. The original frontend remains available.

[HyperSpeed V3](HYPERSPEED-V3-REPORT.md) contains the user observations, daily01, detail01, native01 and the PNG cast results. Native02 was interrupted during warmup due to GPU contention. The isolated server exited, the GPU lock was released and no completed image exists for this experiment. All measured caches are E3. Python regression suite passed 149 tests with BLACKWELL_TEST_BLEND=1. Rust passed fourteen tests plus CPU loopback probes. The Rust worktree includes the reversible 30/24/16 and 20/16/10 preset selector. Cache state is local to each sampler call. The isolated PNG4 encoder passed a CPU screen and an eight-submission integration run. The Rust client also reconstructed both synthetic 18/20-node V5 graphs exactly in a dry run.

The next GPU task is to compare 30/24/16 and 20/16/10 using one resident BALANCED server. Check ownership, process state, disk, available RAM, temperature, GPU activity and the dedicated-memory guard first. Wait for external GPU loads to finish. No other process should be stopped. From the root use the project venv.

```powershell
$py = ".venv/Scripts/python.exe"
$b = "benchmarks/blackwell"
& $py "$b/handoff/owner.py" status
& $py "$b/gpu_guard.py"
if ($LASTEXITCODE) { throw "GPU busy" }
& $py "$b/paired_v2.py" reference01 --profiles BALANCED --compare daily --seeds 71400 71401 71402
if ($LASTEXITCODE) { throw "Keep the incomplete run for review" }
$d = ".blackwell-runs/v3/reference01/BALANCED"
& $py "$b/sampling_v3.py" $d
& $py "$b/perceptual_gate.py" "$d/control" "$d/candidate" "s*_n40.png" "$d/perceptual.json"
```

After the visual review, test the pending TRT_STREAM hypothesis in a new directory using paired_v2.py native03 --daily --profiles TRT_STREAM HYPERSPEED --seeds 70300 70301 70302 and native_report.py .blackwell-runs/v3/native03 --trt TRT_STREAM. No GPU job has been scheduled to start in the background. The runner refuses to overwrite a directory. Inspect actual progress before starting another job.

## Historical state from 2026-12-11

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

## 2026-12-12 HYPERSPEED checkpoint
- Agents: Claude (NVFP4 static/recalibration, TeaCache sweeps, handoff tooling), then Codex (held-out validation, PNG compression level, RRDBNet autocast probe, TaylorSeer/Cache-DiT licence review), then Claude again after the quota reset.
- Rejected (R): W4A4 NVFP4 on V5 Turbo MLPs (not a calibration issue; luma shift, PSNR 16 vs 22.7 noise floor); one FP16 autocast scope for RRDBNet (no speedup).
- Best config is still E3: TeaCache K 0.20 / Face 0.25 (+ PNG compression level 1). Five held-out pairs 421-425: median 21.1 s vs 24.9 s BALANCED, PSNR 31.8, SSIM 0.988, but EyeDetailer refinement is lost on some seeds, so the speed partly comes from a missed refinement. Do not promote.
- Safe and merged-ready: Save Image (Advanced) PNG compression_level (default -1 = unchanged), identical pixels, node 0.44 s vs 1.97 s.
- Open: first-order residual prediction vs hold-last on seeds 421/415; SAM/YOLO and VAE profiling; W4A16 break-even; opt-in HYPERSPEED profile. 10 s is not reachable with equivalent quality (KSampler floor ~14 s).
- Quota tooling: benchmarks/blackwell/handoff (statusline_quota.py, quota_check.py, launch_codex.ps1 with the unelevated sandbox).

## 2026-12-12 — V2 takeover, supersedes earlier instructions

Use blackwell-dev exclusively. Main and the stable tag remain at 26f92c374. The old daily totals used inverted conditioning. See benchmarks/blackwell/results/INVERTED-CONDITIONING.md. No W4A4 or layer sweeps to repeat. K 0.20 / Face 0.25 with PNG 1 is an E3 comparator. Cache windows in experimental_nodes/blackwell_v2 are scoped per sampling call. Do not ship a profile until a new holdout passes.

The first pilot had a client stall on BALANCED 60201 and an unexpected OS restart during Portable 60202. The old server and runner were confirmed gone. The separate reverse-order pilot02 started with seed 60200 for warmup, then 60202 and 60201. Check process, logs, PNGs and the GPU lock before resuming. Never infer success from folder existence. See the current handoff for progress.

## Isolated follow-ups after the paired reference and managed TensorRT trial

Use the updated commands in HYPERSPEED-V3-REPORT.md to compare each of BLEND, PNG4 and KV64 to PNG1. They target CPU tile composition, parallel PNG compression and bounded KSampler text projections respectively. Keep separate servers, record actual dispatch and check individual RGB differences, crop counts and server timings. The CPU checks do not promote a GPU profile. Recheck the external GPU guard each time.

PROTECTED is a distinct portrait experiment. Follow the report for its two-attempt accounting. Review margin, crop counts and false retries independently. A 256-save headless CPU client test and detector replay passed. Keep the first Brave/WebView2 comparison excluded. Run no GUI comparisons while a game is active.
