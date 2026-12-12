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

## Pending
See benchmarks/blackwell/HANDOFF-CODEX.md.
