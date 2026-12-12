# Overnight HYPERSPEED report (incremental)

Agent: Claude Sonnet 5.5 until handoff. Transfer state: mechanism prepared (launch_codex.ps1, quota statusline), not triggered.

## Best measured so far (single seed, not promoted)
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

## Pending
See benchmarks/blackwell/HANDOFF-CODEX.md.
