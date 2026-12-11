# Performance

Workflow: Anima 832x1216, 30 steps, FaceDetailer 768/24, EyeDetailer 512/16, 4x-AnimeSharp, 2 LoRAs. RTX 5060 8 GB. Warm medians, same seeds.

| Step | Total | Class |
|---|---:|---|
| Start | 73.1 s | - |
| + fp16 upscaler + fp16 accumulation | 55.4-55.7 s | E1+E2 |
| + Kitchen INT8 attention | 50.8-51.1 s | E2 |
| + Kitchen AdaLN | 45.0-45.3 s | E1 |
| + addcmul promotion | 43.85 s | E0 |
| ComfyUI Portable 0.47.0 | 70.2-70.6 s | - |

Stability: 10 consecutive runs 42.0-43.9 s after a 50.6 s cold first run; RAM 9.0-9.3 GB, VRAM ~5.8 GB, no growth. LoRA strength 0.8 -> 0.3 -> 0.8 reproduces the first output bit for bit.

Rejected: SageAttention 3 FP4 (visible quality loss, needs torch 2.14.1), torch 2.14.1 (~5% slower), torch.compile via Anima Booster (shape error), FP8 microbenchmark only (no end-to-end result yet), memory-policy changes, LoRA overhead (0 s measured).

Raw notes: STATUS.md, OVERNIGHT-REPORT.md. Only Anima was measured.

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
