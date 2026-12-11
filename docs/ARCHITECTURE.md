# Architecture

Blackwell changes are deliberately small and local to keep upstream sync cheap:

- `comfy/ldm/cosmos/predict2.py`, `position_embedding.py`: Anima/Cosmos blocks.
- `comfy_extras/nodes_upscale_model.py`: fp16 upscaler.
- `blackwell_profile.bat`: profile selection through existing ComfyUI flags.
- `benchmarks/blackwell`: measurement tooling.

A dedicated Blackwell module (detection, profiles, diagnostics) is planned for v0.2.
