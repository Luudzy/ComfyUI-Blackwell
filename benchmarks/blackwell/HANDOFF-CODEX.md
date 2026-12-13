# HANDOFF-CODEX — BLACKWELL HYPERSPEED, ROAD TO 10 SECONDS

## V4 checkpoint · 13 December 2026

User resumed after the pause below. See DEVELOPMENT-CHECKPOINT.md and COMMUNITY-OPTIMIZATION-RESEARCH.md for current evidence. The SAM, BLEND, PNG4, KV64, VAE2D, forecast, DCT, W8A8 and three sampling studies are complete as development screens. The previous plan to run reference01 is historical. Keep each run directory intact. The first two measured seeds do not demonstrate stability or visual equivalence.

Native client work is on experimental/native-ui-rust at e86f22939. The release CLI passed the real complete synthetic Anima fixture including metadata, output SHA-256 and refinements. The optional native inference route is a separate loopback contract prototype. Keep ComfyUI as the default and preserve the original frontend.

Use the existing ownership protocol. This was a direct Codex session. Do not restart the old Claude Goal, claim another process's lock or stop external apps. Keep all model and Portable directories read-only. Validate the current GPU before starting a new experiment. Use only fresh output names.


### Latest measurements and next action

The new native03 stream trial completed after the older interrupted native02. With matched crops, HYPERSPEED 24.043 s and TRT_STREAM 23.224 s warm. TRT cold 140.484 s. E3 only. Diagnostic teacher01 scored both forecasts on full trajectories. Last-output hold had lower relative L2 at every scored point, including the protected tail. Do not repeat these trials as new holdouts. Read the end of COMMUNITY-OPTIMIZATION-RESEARCH.md.

First isolate iris changes with fixed reference eye and face boxes from synthetic PNG1, TEA_K and HYPERSPEED on 70301/70302. Measure iris hue, highlight and edge changes under K-only versus K plus face caching on identical crop geometry. Then evaluate unseen seeds 71500 (warmup), 71501 and 71502 after checking those IDs are unused. Separate true detection changes from numerical drift. Keep TRT_STREAM out of the iris test. Its next independent test needs the equivalent PNG1 graph without TeaCache on both arms. Keep sampler and cache studies independent. No job is scheduled.

## Historical pause · 2026-12-13 09:00 BRT

No autonomous restart. Follow the P0 order at the top of DEVELOPMENT-CHECKPOINT.md when resumed. Earlier ordering below is historical. The first action is individual SAM mask verification with new corrected pre-eye samples, before integrating the shared embedding into an isolated GPU run. The CPU replay is recorded in HYPERSPEED-V3-REPORT.md and .blackwell-runs/v3/sam-pause01.log. No timed two-eye GPU result exists.

Engine experiment 1f23071b4 has three passing isolation tests. Native UI code d699296db, checkpoint b758c0322, has 17 passing Rust tests, synchronized scalar editing and exact 64-bit seed transport. Read NATIVE-UI-STATUS.md in D:/projetos/comfyui-native-ui before release compilation. Retain main at v0.1.2. Recheck live processes, GPU lock, memory guard and fresh output paths before any GPU work. Do not terminate external applications.


## V3 · 2026-12-13

The latest CPU checkpoint includes BLEND, PNG4, KV64 and the PROTECTED portrait retry. All are pending controlled GPU validation. No promotion from CPU tests. The UI branch includes a two-preset inspector, 14 Rust tests and a 256-job headless transport comparison. The full engine test command uses BLACKWELL_TEST_BLEND=1 with pytest on tests-unit/blackwell_test and tests-unit/comfy_extras_test/save_image_advanced_preview_test.py. The native test requires local Windows clang++. Preserve incomplete directories and use fresh run names.

Keep Codex ownership exclusive while the active goal continues. The separate UI checkout is experimental/native-ui-rust. Do not automatically start a second agent. The latest results are in HYPERSPEED-V3-REPORT.md. Preserve .blackwell-runs/v3/native02 as an interrupted warmup due to GPU contention.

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

## Historical V2 work — 2026-12-12

Codex is developing blackwell-dev. All older handoff tasks below are historical. Do not start another agent. Inspect owner.py status, active process creation times, port 8190 and gpu.lock before using the GPU. Git and the stable tag were checked. Use 26f92c374 as the v0.1.2 reference.

The conditioning fix and recovery are committed. Historical run2 is inverted, run4 is diagnostic and run5 is incomplete. The pilot01 Portable process was interrupted by an OS restart. Keep its partial records. The reverse-order pilot02 uses identical settings and seed 60200 as warmup. Verify using paired_report.py, then run the TensorRT RRDB trunk in isolation. TensorRT bindings are local to .blackwell-runs/v2/trt-10.16.1. See OVERNIGHT-HYPERSPEED-REPORT.md for block measurements. No release approval.

## Historical transfer from Claude

## Ownership protocol (read first)
- The single source of truth is `.blackwell-runs/owner.json`, managed by `benchmarks/blackwell/handoff/owner.py` (status | transfer | finished | validate | claim | gpu-acquire | gpu-release).
- `launch_codex.ps1` starts Codex through `codex_wrapper.ps1`, which records the real exit with `owner.py finished <code>`. Claude then ends its own turn and Goal loop: the project Stop hook (`.claude/settings.local.json`, git-ignored) returns `continue:false` while the Codex process is alive. Claude must not poll, sleep or write waiting messages; it is woken only by the user or by one scheduled wake-up at the quota reset.
- Codex must update this file and leave tracked edits committed before it exits. Then `owner.py validate` checks: process gone, no GPU lock, no benchmark server, final message newer than the transfer, this file updated, clean tracked tree. Only `validate` plus `claim` returns the workspace to Claude.
- GPU: one heavy job at a time, held through `gpu.lock` (stale locks of dead processes are cleared). Check `owner.py status` before starting a server.

## Codex checkpoint (2026-12-12)

- Work is on `blackwell-dev` at `0e339e34a` with local working-tree edits recorded below. Local `main` and `blackwell-v0.1.2` both point to `26f92c374`. Repo-local Git identity is Luudzy. The existing origin is Luudzy/ComfyUI-Blackwell.
- Header checks verified the source and four derived safetensors. Latest is `v5_nvfp4_e12r.safetensors` (04:38:43 UTC, 3,892,828,940 bytes), with 12 quantized linears and 12 input scales. The previous static W4A4 rejection still applies. The source checkpoint was kept read-only.
- Seed 415 completed the K 0.25 / Face 0.20 set against BALANCED. Across 411–415, total median 30.49 vs 39.90 s. The candidate changed amber eyes to green on 413. Both K 0.20 variants preserved the 413 eyes. The Face 0.15 and Face 0.25 variants measured 32.29 s (IQR 6.31, SSIM 0.9826) and 30.35 s (IQR 4.08, SSIM 0.9814).
- Held-out paired seeds 421–425, after warmup on 420, alternated BALANCED with K 0.20 / Face 0.25 / PNG 1 on one server. Total median 24.85 vs 21.11 s, IQR 10.38 vs 2.82 s, PSNR 31.83 dB, SSIM 0.9878. Three seeds naturally had no face refinement. On seed 421 BALANCED performed eye refinement (3.65 s) and the candidate ran the detector without refinement (0.26 s). E3, promotion blocked.
- Reducing Face to 0.15 or caching Face 0.20 alone also missed eye refinement on 421. Capping both windows at 0.85 restored both refinements with exactly the BALANCED pixels (32.25 vs 33.68 s, including PNG level 1). KSampler and FaceDetailer timings returned to BALANCED. K 0.20 alone plus PNG 1 reached 36.42 s vs 39.90 s on 421, 412, 413, 415 and 424, but lost eye refinement on 421 and 415. Do not promote these cache settings.
- PNG post-processing shipped in the working tree as an optional compression field on Save Image (Advanced). Level 1 versus default preserved decoded pixels and PNG metadata via the API across four 3328×4864 images. Median save node 1.97 to 0.44 s, median size 6.96 to 8.65 MB. The default path and inherited workflow compatibility are covered. Focused PNG/EXR suite: 13 passed.
- Isolated 4x-AnimeSharp RRDBNet: per-tile FP16 autocast at 2.5658 s median vs one context at 2.5734 s, 5 repetitions each. Exact FP32 output and identical 2,230,278,144-byte allocator peaks. Retain per-tile contexts.
- Local raw logs, quality JSON and eye crops: `.blackwell-runs/codex-validation/{thresholds-valid,final,eye-gate,sampler-only}`, `thresholds_review.json`, `upscale_autocast.json`. Scratch tools and images are git-ignored. See `OVERNIGHT-HYPERSPEED-REPORT.md` for timing tables and project notes in Obsidian.

- The Obsidian project note was updated and verified. Rebuilding the vault-wide graph index failed on its write ACL. The note remains available at its project path.

### Status after the quota reset (Claude)
Detailer profile, fewer-step sweep, W4A16 reasoning and the HYPERSPEED recipe (docs/PROFILES.md) are done. All experiments are closed; first-order prediction was measured and rejected (results/predictive_cache_v1.json). 10 s is not reachable without removing work.

### Next exact step

1. Prototype a read-only residual trace in an isolated benchmark using the Anima model patcher and full V5 Turbo workflow. Compare first-order prediction against hold-last at the same candidate skip points on 421 and 415. Scope the history to each sampling call. Promote to another rendered holdout only if the trace improves prediction error and the renderer preserves the eye refinement on both probe seeds.
2. Profile SAM/YOLO and VAE costs using the recorded refinement cases. The PNG compression control is available now. Any lower step count remains a separate visual experiment.
3. For mixed precision, verify available W4A16 GEMM support and break-even on real sampler and crop shapes before connecting `comfy_blackwell/precision.py`. The existing W4A4 calibration and the two autocast scopes are closed for their tested setups.

Tracked working-tree edits: `comfy_extras/nodes_images.py`, `tests-unit/comfy_extras_test/save_image_advanced_preview_test.py`, `docs/PROFILES.md`, `STATUS.md`, `WORKLOG.md`, this handoff and `OVERNIGHT-HYPERSPEED-REPORT.md`.


## Mission
Experimental opt-in HYPERSPEED profile for the daily Anima V5 Turbo workflow (832x1216, 30 steps, FaceDetailer 768/24, EyeDetailer 512/16, 4x-AnimeSharp, final 3328x4864 PNG saved) on RTX 5060 8 GB, SM120, Windows.
Milestones: 35 / 30 / 25 / 20 / 15 / 10 s. Never fabricate gains; never remove Detailers, lower resolution or skip saving; QUALITY and BALANCED stay intact.
Classes: E0 bit-exact, E1 justified numeric equivalence, E2 validated visual approximation, E3 experimental, R rejected. A candidate is promoted only with quality evidence on unseen seeds.

## Rules
Branch blackwell-dev (main stays v0.1.2, no new stable release, no force push). Git identity Luudzy (repo-local config). Run benchmarks/blackwell/check_publish.py before pushing. Never publish models, LoRAs, caches, images.
One heavy GPU job at a time. Check process ownership before killing. Do not touch drivers/BIOS/clocks, ComfyUI Portable (F:/ComfyUI_windows_portable), original checkpoints, personal files. No paid services, no credential changes.
Executor-cache trap: confirm node "2:KSampler" (and 24/44 FaceDetailer when a face exists) appears in per-node times. Some seeds produce no face, then Detailers do not run: record it.

## Environment
Python: D:/projetos/comfyui/.venv/Scripts/python.exe (verified torch 2.12.1+cu130 and Comfy Kitchen 0.2.43). Server: `.venv/Scripts/python.exe main.py --listen 127.0.0.1 --port 8190 --fast fp16_accumulation --use-ck-attention`.
Workflows (API json, git-ignored): .blackwell-runs/daily_v5.json (base), daily_tc_*.json / daily_tck_*.json (TeaCache), daily_e12s.json etc.
Runner: `.venv/Scripts/python.exe benchmarks/blackwell/run_ws.py http://127.0.0.1:8190 <wf.json> 399,401,402 <outdir>` (399 = warmup). Quality: benchmarks/blackwell/quality_metrics.py <ref_dir> <cand_dir> <glob>. References: .blackwell-runs/out_BASE (BALANCED, seeds 399,401-403), out_BALANCED.
Models: source V5 Turbo at F:/ComfyUI_windows_portable/ComfyUI/models/diffusion_models/One obsession_animaV5turbo.safetensors (read only). Derived (local, never publish, 3.1–3.9 GB each) in D:/projetos/comfyui/models/diffusion_models/: v5_nvfp4_mlp48_static (46 layers), v5_nvfp4_e12_static, v5_nvfp4_e12_dyn, v5_nvfp4_e12r. Disk D: had 59 GB free at start; delete derived files you no longer need.
Converter: benchmarks/blackwell/make_nvfp4_v5.py <src> <dst> --sens results/sensitivity_v5turbo_mlp.json --max-err X [--amax same.json --margin M] (needs the GPU; stop the server first).
Obsidian: F:/OBISIDIAN/Ludy/06-Projetos/ComfyUI Blackwell Edition (project notes only). Obsidian MCP was down (ECONNREFUSED) in this session; edit the markdown files directly and run the vault's build_graph_index.py after.

## Done this session
- Validated v5_nvfp4_mlp48_static: 869 keys, 46 NVFP4 layers (name says 48; blocks 2.layer1, 23.layer1/2... partly excluded), 46 input_scale finite (0.002-0.129). A leftover incomplete .tmp file (comfy_quant zeroed, no scales) was deleted.
- Loader/Booster/DynamicVRAM/LoRA: loads, "prepared for dynamic VRAM loading", 280 patches attached (same as the fp16 baseline, so LoRAs are applied).
- Results (seed 401 vs BALANCED; file results/nvfp4_static_v1.json):
  - 46 layers static: KSampler 14.4 s (baseline 18.5) but PSNR 13 dB, different subject, Detailers did not run. R.
  - 12 layers static (max-err 0.002, margin 2.0): KSampler 16.8 s, total 37.5 s (baseline run 41.6 s), both Detailers ran, same character/composition, PSNR 15.6, SSIM 0.77, luma x1.03. E3, single seed.
  - 12 layers dynamic: KSampler 17.1 s, PSNR 12.8. Static beats dynamic at equal layers.
- Not yet verified: that the SM120 FP4 kernel and the static scale are really used at runtime (add a counter/log in a throwaway script, not in comfy/), saturation rate of static activations, NaN/Inf scan.
- Claude quota mechanism: statusLine wrapper installed in ~/.claude/settings.json (backup settings.json.bak-quota; there was no statusLine before). It writes .blackwell-runs/quota.json (git-ignored) once Claude Code refreshes the statusline. benchmarks/blackwell/handoff/quota_check.py prints OK/PREPARE(75%)/HANDOFF(85%)/UNKNOWN. launch_codex.ps1 is the single-attempt launcher. Codex 0.176.0 found, uses existing login; sandbox workspace-write.

## Earlier knowledge (do not repeat)
baseline_v5turbo_2026-12-11.json (Portable 60.2 s, QUALITY 51.5, BALANCED 35.1 median); sensitivity_anima_v1.json (400 layers); sensitivity_v5turbo_mlp.json (56 MLPs + stage C amax); TeaCache runs (K variant ~equal quality, small gain; ALL variant skips KSampler/VAE in the timings = executor cache, invalid; thresholds 0.3/0.5/0.8: 0.3 fine, 0.5+ degrades); GEMM benchmarks (dynamic activation quantization removes most of the NVFP4 gain; static scale recovers ~2.2-2.3x on MLPs; ConvRot/W4A8 lose on MLP shapes).

## Recalibration result (this session)
benchmarks/blackwell/calib_server.py + calib_analyze.py record real activations (3952-token sampler, Detailer crops, LoRAs). Recalibrated 12-layer static NVFP4 (v5_nvfp4_e12r): KSampler 16.7 s (-9%) but PSNR 16.1 / SSIM 0.74 / luma x1.20 vs BASE on seeds 401-403. Noise floor of accepted approximations vs BASE: QUALITY(bf16) 22.7 dB/SSIM 0.86; TeaCache K 38.1 dB/0.989; TeaCache 0.3 23.7 dB/0.93. Calibration is not the cause; W4A4 NVFP4 MLP on V5 Turbo is R. Possible new hypotheses only: NVFP4 weights with fp16 activations plus low-rank correction (SVDQuant-style), or layer2-only in blocks 3-10; low priority (gain <= 9% KSampler).
Quota statusline works: quota.json showed five_hour 74% / seven_day 46% at 04:42 UTC. Codex launcher test (read-only) succeeded with the unelevated sandbox (the elevated one fails with ACL error 5).

## TeaCache results (this session, results/teacache_ksampler_v2.json)
K 0.20: PSNR 35.2 / SSIM 0.983, KSampler 16.4 s. K 0.25: PSNR 32.6, KSampler ~14.9 s. K 0.30: cliff (23.7). K 0.25 + FaceDetailer TeaCache 0.20: FaceDetailer 9.3 -> 3.1-3.8 s, total 23.6-29.5 s (BALANCED median 35.1), PSNR 33.0/SSIM 0.979 (workflow .blackwell-runs/daily_tcKF.json). Seed 401 eye colour changed yellow->green already with K-only 0.25 (visual drift, not blur). Helper scripts: benchmarks/blackwell/handoff/workflow_batch.sh <seeds> <names...> (one server, one run log per name in .blackwell-runs/run_<name>.log, images in out_<name>), variant_pipeline.sh.

## Next exact step (REVISED 2)
0. DONE: tcKF on unseen seeds 411-414: median total 28.5 s vs 40.5 s BASE, PSNR 26.2, SSIM 0.967, visually equivalent on seed 412 (E2 candidate). Best measured config: .blackwell-runs/daily_tcKF.json. Turning it into an opt-in HYPERSPEED profile (launcher/doc, no change to QUALITY/BALANCED) is still to do.
1. (partly done) Review face/eye crops visually (crop script idea: cv2 crop of out_*/sNNN_n40.png, face approx y 700-1500, x 1000-2400 on 3328x4864) and check Detailers ran.
2. Try EyeDetailer TeaCache only if it runs often (it ran 1 of 3 seeds); try K 0.20 + Face 0.15/0.25; TaylorSeer/Cache-DiT study (licenses!).
3. Post-processing: PNG save ~1.8 s, upscale 2.9 s, SAM/YOLO inside Detailer, VAE; then adaptive steps (24/20) as a separate class.
Previous revised step (a) is covered by 1-2 above.

## Next exact step (REVISED, superseded)
Skip the NVFP4 items below. Go to: (a) TeaCache KSampler-only thresholds 0.1/0.15/0.2 (variant_pipeline-style: fresh server per variant, seeds 401-405, compare to out_BASE; K variant already measured: -1.6 s, 38 dB), selective TeaCache in FaceDetailer; (b) post-processing: PNG save ~2 s, 4x-AnimeSharp ~3 s, VAE, SAM/YOLO; (c) Detailer cost (Face ~10 s): profile steps vs crop size; (d) adaptive sampling step sweep as a separate classed experiment. Old plan kept for reference:

## (old) Next exact step
(1 done) e12 static on seeds 401-403: KSampler 16.7-16.8 s (-9%), but median PSNR 16.3, SSIM 0.77, luma x1.15; on seed 402 no face was produced so the Detailers were skipped. Not promotable as is.
1. Calibration is the suspect: stage C amax came from 8 samples x ~48 tokens; recalibrate with full-size (832x1216, ~3952 tokens) sampler-step activations across sigma and with the LoRAs applied, check saturation per layer, and retest e12 static. If still divergent, reject static NVFP4 for V5 Turbo and move to cache/post-processing work.
2. Then sweep layer count (e.g. 20, 28) with static margin 2.0-3.0 choosing layers by sensitivity AND with per-layer saturation check from stage C; keep block 0-1 and 26-27 in fp16.
3. Combine the surviving checkpoint with AnimaTeaCache 0.1-0.3 (KSampler only) using fresh servers per variant. Then post-processing profiling (VAE, RRDBNet, PNG encode ~2 s, SAM/YOLO).
Not started: Mixed Precision engine wiring (comfy_blackwell/precision.py), adaptive sampling step sweep, TensorRT RRDBNet (use isolated env), TaylorSeer/Cache-DiT study.

## Completion criteria
Best validated profile documented with median and IQR over >=5 unseen seeds, quality gate passed, HYPERSPEED opt-in only, docs/Obsidian updated, OVERNIGHT-HYPERSPEED-REPORT.md final.

## Git state at update
Branch blackwell-dev. See `git status` / `git log -5`. Untracked .bat files in the repo root belong to the user: do not commit them.
