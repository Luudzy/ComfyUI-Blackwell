# Comfy Kitchen audit (comfy-kitchen 0.2.43, Apache-2.0)

Static audit on Windows 11 / RTX 5060 (SM120, torch 2.12.1+cu130). "Declared" = the backend constraint registered in Kitchen; **nothing here has been executed on SM120 yet** (GPU is reserved for the sensitivity sweep). Runtime validation is listed under Pending.

| Format | ComfyUI quant key | Kitchen API | Weights | Activations | Calibration | CUDA min CC (declared) | Backends found |
|---|---|---|---|---|---|---|---|
| NVFP4 | `nvfp4` | `quantize_nvfp4`, `scaled_mm_nvfp4`, `dequantize_nvfp4` | uint8 packed E2M1, E4M3 block scales (16), fp32 tensor scale | Dynamic NVFP4 (same format), per-tensor scale from amax | None (max); optional stochastic rounding | scaled_mm 10.0, quantize any | cuda, eager |
| SVDQuant W4A4 | none registered in `QUANT_ALGOS` | `quantize_svdquant_w4a4`, `scaled_mm_svdquant_w4a4` | int4 packed (N, K/2) + wscales (K/64, N) + LoRA up | int4 with smoothing + LoRA-down, group 64 | **Needs offline** smooth factors and low-rank factors (not produced by Kitchen) | 8.0 | cuda, eager |
| ConvRot W4A4 | `convrot_w4a4` | `quantize_convrot_w4a4_weight`, `convrot_w4a4_linear` | int8-stored W4 after group rotation (256) | Quantized in-kernel (`quantize_input: False` in Comfy) | None (rotation + absmax) | 7.5 | cuda, eager |
| W4A8 INT8 | `asym_w4a8_int8` (also `w6a8_int8`, `w5a8_int8`, `w3a8_int8`) | `quantize_w4a8_int8_weight`, `w4a8_int8_linear`, `w4a8_packed_linear` | int8 codes with codebook, fp8 group scales (16) | INT8, in-kernel | Codebook choice (kurtosis probe), optional scale search; no activation calibration | 7.5 (packed 8.0) | cuda, triton, eager |
| AWQ W4A16 | none registered | `gemv_awq_w4a16` | int32 packed int4 + group scales/zeros (64) | bf16/fp16 | Needs offline AWQ scales; GEMV for small batch only | 8.0 | cuda, eager |

## Findings
- Comfy already loads `nvfp4`, `convrot_w4a4`, `asym_w4a8_int8`, `w6a8_int8` (and 3/5-bit variants) from per-module `comfy_quant` metadata, so no new linear op is needed to try them: derive a checkpoint with converted weights.
- SVDQuant and AWQ have Kitchen kernels but **no ComfyUI layout/format**. Using them needs an adapter plus an offline calibration step. Do not write new kernels.
- Every listed function has a CUDA backend that declares CC <= 10.0, so SM120 is allowed by constraint. The Windows wheel ships the CUDA backend (`list_backends`: cuda available, hip/ascend unavailable).
- W4A16 AWQ is documented for modulation-style small-batch layers; it is not a candidate for the 2k-token Anima GEMMs.
- The W4A8 API mentions stochastic rounding so a merged LoRA is not rounded away, and a requantize path; LoRA behavior with Anima is untested.

## Pending (GPU, after the sweep)
1. Isolated GEMM latency and error per format at the Anima shapes (2304-4000 tokens x 2048/8192).
2. End-to-end denoiser error for ConvRot W4A4 and W4A8 using `layer_sensitivity.py` style analysis.
3. LoRA patching, DynamicVRAM and Anima Booster behavior with quantized weights.
4. SVDQuant needs rank/smooth calibration code before any measurement.
