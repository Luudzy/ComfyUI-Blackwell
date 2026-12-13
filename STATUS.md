# ComfyUI Blackwell Edition

## V4 · 13 December 2026

See [COMMUNITY-OPTIMIZATION-RESEARCH.md](COMMUNITY-OPTIMIZATION-RESEARCH.md) and [DEVELOPMENT-CHECKPOINT.md](DEVELOPMENT-CHECKPOINT.md). The leading warm pilot was TRT_STREAM at 23.224 s versus its HYPERSPEED control at 24.043 s. Two measured 20/16/10 seeds, a face and both eyes, full PNG. First request 140.484 s. E3 due to iris changes and sample size. No profile promotion. Native release e86f22939 matched both full synthetic ComfyUI PNG controls. The sd.cpp backend remains a separate protocol prototype.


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

## 2026-12-11 real workflow audit (branch blackwell-real-workflow)

Workload: the daily Anima workflow (832×1216, 30 steps, FaceDetailer 768/24 steps, EyeDetailer 512/16 steps,
4x-AnimeSharp), prompts sanitized, same seeds 301–303, one process, warm medians. Detections vary with the
image, so compare totals and KSampler time, not Detailer time alone.

| Config | Total | KSampler | Class |
| --- | ---: | ---: | --- |
| A. Current (bf16, torch 2.12.1) | 73.1 s | 33.7 s | reference |
| B. + fp16 upscaler (committed) | −3 s on the upscale node (6.1→3.0 s) | – | numerically equivalent within 1/255 |
| C. B + `--fast fp16_accumulation` | 55.4–55.7 s (−24%) | 24.0–24.4 s | approximate |
| D. C + SageAttention 3 (torch 2.14.1, exp venv) | 51.2 s | 21.9 s | approximate, visible quality loss |

- fp16 accumulation: 43.3 vs 20.4 TFLOPS BF16 GEMM on this card. Same seeds keep composition and colors but
  change fine details, so it is **not** pixel-equal. Launch with `blackwell_profile.bat BALANCED`;
  `QUALITY` keeps bf16.
- SageAttention 3 (FP4) cut attention 4.8–7.9× (cosine 0.981 vs SDPA) and gave a further −13% on the sampler,
  but one of two compared images showed muddy skin shading. Rejected for daily use. Its wheel is built against
  torch 2.14.1 and fails to import on 2.12.1 (`fp4attn_cuda` DLL), so it was only run in `.venv-exp`.
- torch 2.14.1 (Portable's version) is not faster than 2.12.1 here (sampler ~5% slower). The main `.venv` stays on
  2.12.1. Triton 3.8.0 installs and Kitchen's triton backend loads on both torch versions, but the cuda backend
  already covers the Anima ops (adaln, rms_rope), so no gain was expected and none was measured.
- "prepared for dynamic VRAM loading" lines take ~0.1 s and pre-load 77 KB. They do not re-copy the 4 GB.
- Detailer overhead outside sampling is ~1–2 s per region. The cost is the DiT forward itself.
- Not done: FP8/NVFP4, torch.compile via Anima Booster, UI responsiveness, adaptive memory budget, LOW VRAM profile.

### Rejected experiments (2026-12-11)

- torch.compile through Anima Booster (torch 2.14.1 + triton, `.venv-exp`): graph breaks on the Comfy Kitchen CUDA extension
  and a shape error at run time (1024 vs 2048). Rejected unless Kitchen ops are registered as custom ops.
- FP8 matmul: `torch._scaled_mm` measured 81 TFLOPS against 76 TFLOPS for fp16 with fp16 accumulation in the same run,
  so it adds quantization error without extra speed. Rejected. NVFP4 not tested (needs NVFP4 weights, larger quality risk).

### Interface, VRAM and attention findings (2026-12-11, second session)

- UI during generation (same workflow, warm): HTTP p50 3 ms / p95 ~5 ms with spikes of 240–520 ms at model load; WebSocket ~100 KB per run
  and no binary previews; system CPU 23% (comfy ~1 core); a second CUDA client sees p99 4 ms / max 19 ms while the sampler runs at 100% GPU;
  headless and windowed Brave (CDP, `browser_probe.py`) showed frame p95 7–9 ms and a single 112–146 ms long task per run.
  The server/GPU/clean frontend are not the cause. The final PreviewImage is a 13 MB PNG (3328×4864). Not reproduced with a clean profile.
- VRAM: 6.3 GB of 8.16 GB used while sampling (about 1.1 GB belong to other apps), PCIe traffic tens of MB/s, no unloads. Weights stay resident,
  so no memory-policy gain exists in this workflow. LoRAs cost nothing (KSampler 23.6 s with and without the two LoRAs).
- Trace of an fp16 forward (1024², 30 steps): GEMM 15.2 s (cutlass sm80 h16816 kernel), attention 9.1 s, fp32 elementwise and layernorm about 7 s
  (the fp16 path keeps the residual stream in fp32), RoPE 0.6 s.
- Raw `scaled_dot_product_attention` on (B,H,N,D) is 2.4× slower than `attention_pytorch`, so earlier sage3 speedups against raw SDPA were inflated.
  Against `attention_pytorch`: Comfy Kitchen INT8 attention 2.5× faster, cosine 0.9999.
- `--fast fp16_accumulation --use-ck-attention`: **50.8 s and 51.1 s** (seeds 302, 303, warm) against 55.4–55.7 s without it and 73.1 s at the start. E2.
  Visual comparison of two seeds against fp16 alone showed near-identical images. `blackwell_profile.bat BALANCED` now uses both flags.

### Fused AdaLN in Anima blocks (E1)

`Block._fn` in `comfy/ldm/cosmos/predict2.py` now calls `comfy.quant_ops.ck.adaln` (Kitchen fused layernorm + modulation, the same call Flux and Pan2 use)
instead of `layer_norm(x) * (1 + scale) + shift`. Scale and shift are cast to the residual dtype because the kernel returns wrong values with mixed dtypes.
Microbench on (2,1,52,76,2048): 1.21 → 0.57 ms per op, max abs difference 0.004 against the eager fp16 output.

End to end with `--fast fp16_accumulation --use-ck-attention` (seeds 301–303): **45.0 s and 45.3 s warm** (was 50.8–51.1 s); KSampler 21.5 → 18.4 s.
bf16 without flags (deterministic euler, 30 steps): KSampler 32.0 → 29.0 s; images are not bit-identical (PSNR 32–34 dB against the previous bf16 output) but have the same composition.
Visual comparison of three seeds showed equivalent quality. Cumulative: 73.1 s → 45 s on the daily workflow (−38%).

### Mixed-dtype residual addcmul in Anima blocks (E0)

The three residual `torch.addcmul` calls no longer cast the gate and block output to the fp32 residual dtype first; addcmul promotes inside the kernel.
Output is bit-identical (`torch.equal`, and the three workflow images were identical to the previous run). Microbench 0.714 → 0.395 ms per call.
Workflow (fp16 accumulation + INT8 attention, seeds 302/303 warm): **43.85 s** (was 45.0–45.3 s). Unused `residual_dtype` removed.

### Portable comparison (same workflow, seeds 301–303, warm)

Portable (torch 2.14.1, triton-windows, its `run_triton.bat` flags: `--enable-triton-backend --use-pytorch-cross-attention --disable-pinned-memory --preview-method none`,
ComfyUI 0.47.0, run with scratch user/temp/output directories so it was not modified): **70.2 s and 70.6 s** (KSampler 31.3 s, upscale 6.0 s).
Blackwell at the start of the session: 73.1 s. Blackwell now with `blackwell_profile.bat BALANCED` flags: **43.85 s**. The Portable run does not use SageAttention.

### Stability (BALANCED flags, one process)

Ten consecutive full workflows with new seeds: first run 50.6 s (cold), then 42.0–43.9 s with no drift; process RSS flat at 9.0–9.3 GB; VRAM used flat at 5.8 GB (peak 6.4 GB including other apps).
LoRA correctness: strength 0.8 → 0.3 → 0.8 on the same seed gave different, then bit-identical output to the first run, so no stale patches are reused.
Remaining non-GEMM kernel time is about 20% of the sampler (fp32→fp16 copy after AdaLN, gelu, rope, int8 attention). GEMM already runs near 64–76 TFLOPS, so the sampler floor is about 14 s of today's 17.6 s.

## v0.2 experiments (dev branch, RTX 5060, BALANCED flags, same seeds 301-303)

Environment drift note: on the same day the Booster-loader baseline moved from 43.85 s to 45.8-47.6 s with desktop load (KSampler 17.6 -> 19.4 s). Compare only within one session.

| Experiment | Result | Class |
|---|---|---|
| FP8 e4m3 weights (UNETLoader `fp8_e4m3fn`) | 46.8-47.2 s vs 46.1-48.0 s default: no gain | R |
| FP8 matmul (`fp8_e4m3fn_fast`) | 49.2-49.5 s: slower than default | R |
| torch.compile (TorchCompileModel, torch 2.14.1, Kitchen triton backend) | first run 357 s; recompiles per new conditioning/crop shape (KSampler 147 s on seed 2); warm KSampler 22.8 s vs 21.8-22.0 s uncompiled | R |
| torch.compile with Kitchen CUDA backend | fails: Kitchen wrappers call `tensor.__dlpack__`, Dynamo cannot trace it on fake tensors (cause of the earlier shape/trace error) | R |
| NVFP4 GEMM microbenchmark (Kitchen `scaled_mm_nvfp4`, Anima shapes, M=3952/7904) | 167-275 TFLOPS vs ~41 TFLOPS fp16 linear; 2.0-5.6x faster including activation quantization; M<=1024 with N=K=2048 is slower than fp16 | measurement |
| NVFP4 weights end to end (round-to-nearest, no calibration), MLP + self-attn | 40.4-41.0 s vs ~46 s (KSampler -5 s), but images diverge (PSNR about 10 dB) and look washed out; EyeDetailer slower (small token counts) | R as default (E3) |
| NVFP4 MLP only | 41.2-41.7 s; images diverge, muddy shading | R as default (E3) |
| NVFP4 MLP blocks 6-21 only | 42.8-45.0 s; KSampler -2 s; coherent image but not the same as baseline | E3 |

Conclusion: native FP4 tensor cores are real (3-5x on large GEMMs) and are the only front with Amdahl headroom, but naive post-training quantization of Anima breaks fidelity. Next step would need calibrated/mixed-precision quantization (e.g. smoothing via `pre_quant_scale`, keeping sensitive blocks in fp16) and a per-op size threshold for small token counts. Converter: `benchmarks/blackwell/make_nvfp4_anima.py` (reads the source, writes a new file, never touches the original).

## 2026-12-11 (v0.2 in progress, experimental)
- GitHub: fork Luudzy/ComfyUI-Blackwell public; releases v0.1.0 (pre-release) and v0.1.1 (installer). CPU CI green.
- Tools on blackwell-dev: NVFP4 simulator, per-layer sensitivity sweep (resumable v2), report engine, Pareto selection, precision policy (`comfy_blackwell/precision.py`, nothing enabled by default), Kitchen audit (docs/KITCHEN-AUDIT.md).
- Sweep of 400 Anima linears (stage A local, stage B end-to-end) is running; results not yet analyzed. Early evidence: block-scale clipping never helps, local error does not predict end-to-end error.
- No quantized profile exists. BALANCED/QUALITY unchanged.
- Pending GPU tests: per-format GEMM at Anima shapes, ConvRot/W4A8 end-to-end, LoRA/DynamicVRAM/Booster with quantized weights, resumable sweep dry run.

## 2026-12-11 (later)
- v0.1.2 released from main (updater rework, publish guard). blackwell-dev contains main.
- CORRECTION: server logs (user/comfyui_8189.log, 2026-12-10 20:07-20:12) show the real daily workflow measured earlier (73.1 s -> 43.9 s) ran One obsession_animaV5turbo via AnimaBoosterLoader: fp16 weights, no manual cast (native fp16 compute), 3988 MB fully resident, 448 LoRA patches. Those workflow numbers are valid for V5 Turbo. Only the micro-benchmarks (anima*.json) and the layer sensitivity sweep used the 29B V1 checkpoint. See docs/BOOSTER-INTEGRATION.md.
- Note: `sys.argv` flags set before importing comfy do nothing unless `comfy.options.enable_args_parsing()` is called first (fixed in make_daily_workflow.py; to apply to layer_sensitivity_v2.py after the sweep).
## 2026-12-12 Codex continuation

- Verified the branch, v0.1.2 tag and headers of all four local NVFP4 derivatives. Recalibrated W4A4 remains rejected.
- TeaCache K 0.25 + Face 0.20 reached 30.49 s median vs 39.90 s across seeds 411–415. An iris colour change on seed 413 blocks promotion.
- K 0.20 + Face 0.25 + PNG 1 reached 21.11 s vs 24.85 s against BALANCED on five held-out seeds. Seed 421 lost eye refinement. K 0.20 alone also lost it on 421 and 415. Cache promotion remains blocked.
- Save Image (Advanced) PNG level 1 verified through the API. Decoded pixels and metadata were identical. Median save time 1.97 to 0.44 s, file size 6.96 to 8.65 MB. Focused unit suite 13 passed.
- One autocast context across 4x-AnimeSharp tiles reproduced the output exactly and showed no speedup. Next experiment and local artifacts are recorded in the Codex handoff.

## 2026-12-12 V2 audit

Supersedes earlier daily quality claims and mixed totals. See [provenance and recovery](benchmarks/blackwell/results/INVERTED-CONDITIONING.md). A new paired pilot is in progress. HYPERSPEED remains E3. Stable profiles unchanged.

## V2 checkpoint after restart

Verified the user-requested stop of pilot02 during its third submission. Portable 60202 finished with all refinements in 74.770 s before the stop. The two partial sessions together cover all four profiles but are unsuitable for a pooled ranking. The machine restarted before the next session. The project was clean of active benchmark jobs and port 8190 was free. The first native block screen is recorded in results/rrdb_native_v2.json under benchmarks/blackwell.

## HyperSpeed V3 · 2026-12-13

[Initial daily screen and user measurements](HYPERSPEED-V3-REPORT.md). The 20/16/10 schedule is an explicit experiment. Keep 30/24/16 as the quality reference. No stable changes. Native UI development is isolated on experimental/native-ui-rust.

### Verified build checkpoint

The experimental 20/16/10 pilot reached 26.073 s median for two seeds with one face and both eyes, with visible changes in the iris. Keep E3. The CPU PNG optimization passed byte comparisons and the 90-test focused suite. No ranking uses instrumented runs. The second TensorRT warmup stopped due to competing GPU activity. See DEVELOPMENT-CHECKPOINT.md for the next paired study. The [separate UI branch](https://github.com/Luudzy/ComfyUI-Blackwell/tree/experimental/native-ui-rust) has two compiled Windows programs and a tested loopback client.

### CPU and workflow verification

The 125-test suite covers the revised sampler cache, dynamic PNG options and parallel DEFLATE. The isolated CPU benchmark saved about 0.15 s per PNG with four stripes. The actual backend dispatched the encoder twice in an eight-output Rust probe. No change to production profile defaults. The 30/24/16 comparison and managed TensorRT run still require exclusive GPU access.

The new BLEND experiment compiles C++ and passed full-resolution CPU tests for random tiles and manipulated overlap regions. Both layouts matched the reference bit for bit. 131 tests passed with the native test enabled. BLEND has no full GPU run yet.

KV64 keeps a bounded per-sampler text projection cache. First V5 cross-attention block verified on CPU with real weights, synthetic inputs and eight bit-exact comparisons. GPU dispatch and quality remain unvalidated. 142 tests passed with native coverage.

### Detector and native UI checkpoint

149 focused Python tests with the native compositor, 14 Rust tests, eight interactive protocol submissions on CPU and four headless client series of 64 outputs. The inspector supports reversible step presets on the known detector chain. One-to-one region diagnostics confirm a minimum fixed-eye SSIM of 0.629 for daily01 HYPERSPEED. The opt-in PROTECTED retry requires actual GPU validation. No stable changes.

## 2026-12-13 · User pause

Checkpoint in DEVELOPMENT-CHECKPOINT.md. The SAM CPU probe verified two combined masks. Full workflow validation is pending. Rust editor d699296db with 17 tests is preserved on experimental/native-ui-rust. No release or live GPU run during this checkpoint.

## V4 resumed · 2026-12-13

User requested community optimization work after the 09:00 pause. Real post01 and spectrum01 sessions completed on the RTX 5060. Each of 33 saved images includes a face and two refined eyes. Review the V4 research ledger for per-seed validation, exclusions and follow-ups. Main and production defaults remain unchanged.
