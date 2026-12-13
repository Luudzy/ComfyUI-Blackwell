# Overnight HYPERSPEED report (incremental)

Claude Sonnet 5.5 started these experiments. Codex resumed the branch after the transfer.

## Initial single-seed NVFP4 result
v5_nvfp4_e12_static: total 37.5 s vs 41.6 s BALANCED on seed 401 (KSampler 16.8 vs 18.5 s), E3. Daily baseline medians: Portable 60.2 s, QUALITY 51.5 s, BALANCED 35.1 s.

## Experiments
| Candidate | KSampler | Quality vs BALANCED (seed 401) | Class |
|---|---|---|---|
| NVFP4 46 MLP layers, static | 14.4 s | PSNR 13.0, subject changed, Detailers skipped | R |
| NVFP4 12 MLP layers, static | 16.8 s | PSNR 15.6, SSIM 0.77, same composition | E3 |
| NVFP4 12 MLP layers, dynamic | 17.1 s | PSNR 12.8, SSIM 0.69 | E3/R |

Seeds 402-403 for the 12-layer static candidate: KSampler 16.7/16.8 s, median PSNR 16.3, luma x1.15, and on seed 402 no face was generated so the Detailers did not run. Not promotable.

Caveat: euler_ancestral amplifies any perturbation, so PSNR is low even for visually similar results; visual review is part of the gate. One seed only.

## TeaCache (KSampler-only and FaceDetailer), seeds 401-403, details in results/teacache_ksampler_v2.json
| Variant | KSampler | FaceDetailer | Total | PSNR / SSIM vs BALANCED | Class |
|---|---|---|---|---|---|
| BALANCED | 18.7 s | 9-10 s | 35.1 s median | - | - |
| TeaCache K 0.20 | 16.4 s | 8.3-9.4 s | 30.0-36.8 s | 35.2 / 0.983 | E2 pending |
| TeaCache K 0.25 | 14.7-15.3 s | 7.7-9.7 s | 28.3-35.4 s | 32.6 / 0.979 | E2/E3 |
| K 0.25 + Face 0.20 | 14.6-15.3 s | 3.1-3.8 s | **23.6-29.5 s** | 33.0 / 0.979 | E3, best so far |
| K 0.30 | - | - | - | 23.7 / 0.933 | cliff |
**Unseen seeds 411-414 (K 0.25 + Face 0.20 vs BALANCED):** totals 26.5/30.5/32.2/19.6 s against 42.9/39.9/41.0/22.9 s (median 28.5 vs 40.5 s, -30%), KSampler 15.2 vs 17.6 s, PSNR median 26.2, SSIM 0.967, luma/contrast/saturation ratios 1.00. Seed 412 reviewed visually: same composition, palette, eyes. Class E2 candidate; the same Detailers ran in both.
Seed 401 eye colour changed (yellow to green) with K 0.25; EyeDetailer ran. Quality gate on unseen seeds still pending.

## Codex continuation on 2026-12-12

RTX 5060 8 GB, driver 621.35, PyTorch 2.12.1+cu130, Comfy Kitchen 0.2.43. The real Anima V5 Turbo workflow used 832×1216 at 30 steps, FaceDetailer 768/24, EyeDetailer 512/16, 4x-AnimeSharp and a saved 3328×4864 PNG. KSampler executed for every measured render. Local `main` and `blackwell-v0.1.2` both point to `26f92c374`.

| Screen on seeds 411–415 | Total median (s) | IQR (s) | PSNR (dB) | SSIM |
|---|---:|---:|---:|---:|
| BALANCED | 39.90 | 1.89 | — | — |
| TeaCache K 0.25 / Face 0.20 | 30.49 | 5.71 | 26.23 | 0.9680 |
| TeaCache K 0.20 / Face 0.15 | 32.29 | 6.31 | 30.86 | 0.9826 |
| TeaCache K 0.20 / Face 0.25 | 30.35 | 4.08 | 30.23 | 0.9814 |

The screen reused the saved 411–414 references and added a matched 415 pair. Both K 0.20 variants preserved seed 413's amber eyes. K 0.25 changed them to green. The screening references came from two sessions on the same card.

### Five held-out pairs, seeds 421–425

One server alternated BALANCED and K 0.20 / Face 0.25 / PNG 1 after warmup on seed 420. Output resolution and the workflow stages were fixed. IQR uses linear quartiles.

| Profile | Total median (s) | IQR (s) | KSampler median (s) | Save median (s) |
|---|---:|---:|---:|---:|
| BALANCED | 24.85 | 10.38 | 17.68 | 2.38 |
| K 0.20 / Face 0.25 / PNG 1 | 21.11 | 2.82 | 16.56 | 0.79 |

Median paired difference was 3.80 s. PSNR was 31.83 dB and SSIM was 0.9878. Face refinement ran on 421 and 424. On 421 the EyeDetailer took 3.65 s in BALANCED and 0.26 s in the candidate, with detector-only execution in the candidate. The speed includes that missed refinement. The candidate remains E3.

### PNG compression

Save Image (Advanced) now accepts a PNG compression level. Level 1 gave the same decoded pixels and PNG metadata as the encoder default across four saved 3328×4864 API pairs. Node median was 0.44 s versus 1.97 s and median file size was 8.65 MB versus 6.96 MB. Existing workflows use the encoder default. The focused PNG and EXR suite passed 13 tests.

### Quantization and predictive cache

Header-only checks verified the source and all four local NVFP4 derivatives. The latest, `v5_nvfp4_e12r.safetensors`, has 12 quantized linears and 12 input scales. The established static W4A4 quality rejection stands. A fresh W4A16 kernel or layer selection hypothesis is required before another conversion or renderer run.

TaylorSeer estimates future residual features from temporal differences. The reference implementation is GPL-3.0 and Cache-DiT is Apache-2.0. Cache-DiT's official ComfyUI nodes own their sampler and return IMAGE/VIDEO. An Anima experiment can keep the existing model and Detailer graph by trying first-order residual prediction behind a native ModelPatcher sampling wrapper, with history local to each sampling call. [TaylorSeer paper](https://arxiv.org/abs/2503.06923), [TaylorSeer license](https://github.com/Shenyi-Z/TaylorSeer/blob/main/LICENSE), [Cache-DiT license](https://github.com/vipshop/cache-dit/blob/main/LICENSE), [Cache-DiT integration](https://cache-dit.readthedocs.io/en/latest/user_guide/COMFYUI/)

The raw timings, metrics and contact sheets are in `.blackwell-runs/codex-validation`.

### Eye-refinement probes and upscaler

On seed 421, reducing Face to 0.15 or using Face 0.20 alone missed eye refinement. Capping both cache windows at 0.85 restored both refinements and reproduced every decoded BALANCED pixel. KSampler and FaceDetailer times also returned to BALANCED. With PNG level 1, this took 32.25 s versus 33.68 s.

An independent five-seed KSampler-only probe (K 0.20, native Face and Eye paths, PNG 1) had a 36.42 s median / 6.30 s IQR against 39.90 s / 1.19 s in the saved references. PSNR was 32.59 dB and SSIM 0.9876. Seeds 421 and 415 lost eye refinement, with visible eye-shape and shading changes. The cache remains E3.

For 4x-AnimeSharp RRDBNet, one FP16 autocast context across all tiles reproduced the FP32 output tensor exactly. Five alternated repetitions per path gave 2.5734 s median versus 2.5658 s with per-tile contexts, both peaking at 2,230,278,144 allocated bytes. This isolated 832×1216 test found no speedup. The upscaler code remains at the measured per-tile implementation.

The next cache experiment is to measure first-order residual prediction against the existing hold-last approximation on the 421 and 415 eye cases. Preserve the final denoising steps and validate detection before opening a new five-seed holdout.

## Detailer profile (Claude, after the quota reset)
results/detailer_profile_v1.json: on seed 421 the Detailers spend 94% of their time in sampling (8.4 of 8.9 s); SAM about 1.0 s; YOLO, VAE and paste about 1.4 s. Fixed stages besides the main KSampler: 4x upscale 2.9 s, PNG save 0.4-3 s, SAM/YOLO/VAE about 2 s, so the floor outside the sampler is about 6 s. 10 s total is not reachable without removing work.

## Adaptive sampling (separate class, changes the output)
results/adaptive_steps_v1.json: KSampler 14.1 s at 24 steps, 11.8 s at 20, 9.5 s at 16 (BALANCED 30 steps: about 17.6 s). Every seed becomes a different image (PSNR about 11, SSIM 0.6) with comparable single-image quality; Detailer outcomes change too. It cannot be called equivalent; it is a user parameter choice, not part of HYPERSPEED.

## W4A16 and residual-prediction cache (closed without new runs, reasoning from measured data)
- W4A16 (4-bit weights, fp16 activations): the sampler GEMMs are compute-bound (M about 3952; fp16 with fp16 accumulation runs about 41 TFLOPS, GEMM microbenchmarks in results/). Weight-only 4-bit has to dequantize to fp16 and then run the same fp16 GEMM, so it cannot beat the current path; it only saves VRAM, which the 4 GB V5 Turbo does not need. Kitchen's NVFP4 linear also falls back to dequantize for non-2D operands (see the GEMM audit). Class R for speed.
- First-order prediction instead of hold-last: MEASURED afterwards with an own wrapper (benchmarks/blackwell/predictive_cache_node.py, results/predictive_cache_v1.json). Seeds 411-414, same threshold 0.25, same number of model evaluations: hold PSNR 26.0 / SSIM 0.966, linear PSNR 25.3 / SSIM 0.959. Prediction is slightly worse; class R.

## Pending
See benchmarks/blackwell/HANDOFF-CODEX.md.

## 2026-12-12 — V2 corrections

The previous daily end-to-end timings and visual results are historical. See [conditioning provenance](benchmarks/blackwell/results/INVERTED-CONDITIONING.md). The first-order experiment remains rejected for the tested regime. The earlier claim of an absolute time floor is unproven. Measured GEMM and lossless PNG comparisons remain useful.

A clean pilot uses the [V5 reference graph](benchmarks/blackwell/v5-reference.json) with local LoRAs, fixed eye denoise 0.45 and one final PNG, without diagnostics on the timed path. Use paired_v2.py NAME --source benchmarks/blackwell/v5-reference.json --loras FILE_A FILE_B --seeds 60200 60201 60202. Run paired_report.py on the resulting directory. Repeat in reverse server and measured seed order. The first seed is always excluded. Group by the exact number of face and eye crops. Do not combine different counts or fixed-crop trials.

In pilot01, 60202 had a full face and two eye refinements. BALANCED took 63.98 s, QUALITY 72.49 s and HYPERSPEED 35.05 s. Portable was interrupted during the face sampler. The earlier BALANCED 60201 had a 21.41 s telemetry gap and a client/server timing discrepancy. Keep it excluded. The two BALANCED versus HYPERSPEED pairs showed matching green eyes and winter portrait composition on inspection, with altered lash lines, highlights and eyelids. Full-resolution eye SSIM ranged from 0.671 to 0.709 against quarter-resolution whole-image SSIM of 0.962–0.971. No hand evidence in these portraits. E3.

### Native RRDB probe

Windows RTX 5060, FP16 features, first dense residual block, two source regions. [Measurements](benchmarks/blackwell/results/rrdb_native_v2.json) include 12 CUDA event pairs per method. TensorRT 10.16.1.11 was loaded from an isolated CUDA 13 wheel directory. No model was exported.

| Tile | Eager ms | CUDA Graph ms | TensorRT ms | TRT build s |
|---|---:|---:|---:|---:|
| 128 | 2.591 | 1.247 | 1.021 | 31.16 |
| 512 | 22.332 | 22.295 | 14.075 | 46.19 |

The Graph reproduced both inputs exactly. On 512 the capture plus warmup cost 103.24 ms and reserved an additional 186,646,528 allocator bytes. TensorRT had maximum feature error 0.001953 and relative L2 up to 0.000631. The 512 engine required 251,660,288 context bytes. The profiler recorded 6.63 ms of eager concatenation. Builder levels and stream selection differed between tile sizes. No extrapolation to a whole workflow. [NVIDIA support matrix](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/support-matrix.html) and [PyTorch CUDA graph constraints](https://docs.pytorch.org/docs/stable/notes/cuda.html).

## 2026-12-13 · V3 superseding evidence

The corrected 20/16/10 trials with one face and both eyes reached 26.073 s median in daily01 and 26.108 s in native01 using TeaCache and PNG 1. Same two seeds, reversed order. Changed iris contours keep the method at E3. The initial integrated TensorRT path failed its own stage speed test. See [V3 measurements](HYPERSPEED-V3-REPORT.md) for exact timing boundaries, raw comparisons and excluded attempts.
