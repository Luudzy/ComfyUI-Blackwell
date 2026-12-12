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
