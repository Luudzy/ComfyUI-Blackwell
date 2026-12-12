# Profiles

| Profile | Flags | Class | Notes |
|---|---|---|---|
| QUALITY | none | E0/E1 | bf16 math. Still includes the fp16 upscaler (E1) and fused AdaLN (E1) in code. |
| BALANCED (default) | `--fast fp16_accumulation --use-ck-attention` | E2 | Approximate. Kitchen INT8 attention cosine 0.9999 per op vs the default path. |
| EXTREME | planned | E3 | Not available. |
| LOW VRAM | planned | - | Not available; the reference workflow was not VRAM-bound. |

Fallback: if Comfy Kitchen has no attention support, `--use-ck-attention` logs an error and ComfyUI falls back to its normal attention selection. Remove the flag to disable.
Run: `blackwell_profile.bat QUALITY|BALANCED`.
## Faster PNG saving

In **Save Image (Advanced)**, select PNG and set the advanced `compression_level` field to `1`. The encoder default is `-1`.

On four 3328×4864 Anima outputs, the median save time was 0.44 s at level 1 versus 1.97 s at the encoder default. The saved images had identical decoded pixels and metadata. Median file size increased from 6.96 MB to 8.65 MB.

## HYPERSPEED (experimental, opt-in, E3)

Not a launcher flag and not enabled by default; QUALITY and BALANCED are unchanged. Start the server with the BALANCED flags and change the workflow:

- **TeaCache on the main sampler**: Anima Booster `AnimaTeaCache` (threshold 0.20, adaptive mode) between the LoRA stack and the KSampler.
- **TeaCache on the FaceDetailer only**: a second `AnimaTeaCache` (threshold 0.25) feeding the FaceDetailer model input. Keep the EyeDetailer on the uncached model.
- **PNG**: `compression_level` 1 in Save Image (Advanced).

Measured on the daily V5 Turbo workflow (RTX 5060, same seeds and parameters, Detailers and the 3328×4864 save unchanged): median total 21.1 s against 24.9 s for BALANCED on five held-out seeds (PSNR 31.8 dB, SSIM 0.988). Caveats: the speed-up partly comes from seeds where the EyeDetailer refinement did not run with the cache; thresholds above 0.25 change details (eye colour) and 0.30 breaks fidelity. Check the Detailers ran before trusting a timing. Results: `benchmarks/blackwell/results/teacache_ksampler_v2.json`, `OVERNIGHT-HYPERSPEED-REPORT.md`.

10 s per image is not reachable without removing work: besides the sampler, the fixed stages (4x upscale 2.9 s, SAM/YOLO/VAE about 2 s, save) cost about 6 s, and the main KSampler needs about 15 s.
