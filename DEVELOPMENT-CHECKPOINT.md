# Development checkpoint

## V4 community research · 13 December 2026

The V4 request supersedes the historical pause below. Read [the evidence ledger](COMMUNITY-OPTIMIZATION-RESEARCH.md) first. Work is isolated on blackwell-dev and experimental/native-ui-rust. No release. Keep main and blackwell-v0.1.2 at 26f92c374. GPU work uses one guarded loopback server. Check owner status, guard, running processes, port, disk and memory again before starting any trial.

* SAM per-box CPU masks and real eye-only reuse verified. Full-resolution BLEND, PNG4, KV64 and SAM1 matched PNG1 pixels across 70301 and 70302. No proven total speedup. Keep these experiments local to the runner.
* Spectral modes, DCT, separate K caches, VAE2D, W8A8 QKV and three step schedules now have real SM120 evidence. Keep post01, spectrum01, vae01, vae_detail01, qkv01, reference01, short01 and rust_v4_01 under .blackwell-runs/v3. Keep CPU scores, projections and contact sheets in .blackwell-runs/v4. Never publish the raw folders. Avoid repeating these development seeds as holdouts.
* Native UI e86f22939 built release and matched two full ComfyUI PNGs via the Rust client. Use the separate NATIVE-UI-STATUS.md before testing real frontend round trips. The sd.cpp adapter still needs a real server test.
* Next work should use previously unseen seeds, paired crop sizes and a second prompt family. Investigate the iris differences of K plus face caching with fixed reference crops, preserve the original thresholds, and keep the 30/24/16 reference. Collect independent evidence before combining predictors or enabling adaptive precision.


### Latest measurements and next action

The new native03 stream trial completed after the older interrupted native02. With matched crops, HYPERSPEED 24.043 s and TRT_STREAM 23.224 s warm. TRT cold 140.484 s. E3 only. Diagnostic teacher01 scored both forecasts on full trajectories. Last-output hold had lower relative L2 at every scored point, including the protected tail. Do not repeat these trials as new holdouts. Read the end of COMMUNITY-OPTIMIZATION-RESEARCH.md.

First isolate iris changes with fixed reference eye and face boxes from synthetic PNG1, TEA_K and HYPERSPEED on 70301/70302. Measure iris hue, highlight and edge changes under K-only versus K plus face caching on identical crop geometry. Then evaluate unseen seeds 71500 (warmup), 71501 and 71502 after checking those IDs are unused. Separate true detection changes from numerical drift. Keep TRT_STREAM out of the iris test. Its next independent test needs the equivalent PNG1 graph without TeaCache on both arms. Keep sampler and cache studies independent. No job is scheduled.

## Historical pause · 2026-12-13 09:00 BRT

Resume only on request. The objective remains 10 s experimental at 3328 × 4864, saved PNG with all expected refinements, plus full UI parity. No automatic job or agent restart. Historical ordering below is superseded by this P0 queue. Stable main and blackwell-v0.1.2 remain at 26f92c374.

**Engine** on blackwell-dev at 1f23071b4 before this checkpoint. The CPU SAM 1 probe verified two final masks on saved pre-eye PNGs, including one two-eye warmup. Three new isolation tests passed. See HYPERSPEED-V3-REPORT.md and the local log .blackwell-runs/v3/sam-pause01.log. The adapter is only used by the probe. No inference default changed.

1. First extend evidence for SAM with new corrected pre-eye samples. Use the project venv and `benchmarks/blackwell/sam_regions_probe.py .blackwell-runs/dm F:/ComfyUI_windows_portable/ComfyUI/models --seeds 441 442 448` under CPU-only settings. Keep a new log. Compare individual masks before combining, include a timed two-eye case, then wire opt-in experimental dispatch at the eye SAM input only. Gate the GPU run on encoder counts, refinement counts, matching boxes/crops, PNG and metadata.
2. Check current ownership, GPU guard, ports, game processes, available RAM, VRAM, temperature and disk. If occupied, leave other processes running. On an idle GPU use fresh directories and one job at a time. Compare PNG1 to BLEND, PNG4 and KV64 separately via paired_v2.py --daily with seeds 70300 70301 70302 and native_report.py --blend, --png-stripes or --kv. Verify actual dispatch and final pixels. Test TRT_STREAM with independent stream and persistent workspace against HYPERSPEED. Preserve native02 as interrupted.
3. Run the resident BALANCED reference01 comparison below. Keep 30/24/16 separate from 20/16/10 and evaluate 16/12/8 perceptually with new seeds. Match face and eye counts, inspect irises and address HYPERSPEED drift before promotion. Evaluate two-eye batching with sequential noise and seed controls. Resume CUDA Graphs and native kernel work after profiling.
4. Native UI lives separately on experimental/native-ui-rust, code d699296db and checkpoint b758c0322. See NATIVE-UI-STATUS.md for the full P0 queue. Release binaries, synthetic Anima through Rust, real frontend round trip, remaining widgets and wiring, JS fallback, visual fidelity, Brave/WebView2 comparisons, demand rendering, culling, textures, backpressure, backend management and profiles remain open. Keep heavy builds out of timing windows.

The previous direct owner PID 20452 was no longer alive on return. Verify the current handoff state before resuming. No task requires changing user files or stopping a game.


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
