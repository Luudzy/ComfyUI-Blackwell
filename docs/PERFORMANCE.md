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
