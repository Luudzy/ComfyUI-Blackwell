# Blackwell notes

SM120 (consumer Blackwell). Findings on RTX 5060: ComfyUI's Anima forward is GEMM-dominated (cutlass sm80 kernel, 64-76 TFLOPS); fp16 accumulation roughly doubles BF16/FP16 GEMM throughput in a microbenchmark (43.3 vs 20.4 TFLOPS); SageAttention 3 requires torch 2.14.1 and FP4 attention degraded images. FP8 `_scaled_mm` measured 81 vs 76 TFLOPS in isolation, not yet evaluated end to end. NVFP4 is not yet investigated.
