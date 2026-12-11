# Profiles

| Profile | Flags | Class | Notes |
|---|---|---|---|
| QUALITY | none | E0/E1 | bf16 math. Still includes the fp16 upscaler (E1) and fused AdaLN (E1) in code. |
| BALANCED (default) | `--fast fp16_accumulation --use-ck-attention` | E2 | Approximate. Kitchen INT8 attention cosine 0.9999 per op vs the default path. |
| EXTREME | planned | E3 | Not available. |
| LOW VRAM | planned | - | Not available; the reference workflow was not VRAM-bound. |

Fallback: if Comfy Kitchen has no attention support, `--use-ck-attention` logs an error and ComfyUI falls back to its normal attention selection. Remove the flag to disable.
Run: `blackwell_profile.bat QUALITY|BALANCED`.
