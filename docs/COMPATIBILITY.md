# Compatibility

| Item | State |
|---|---|
| RTX 5060 8 GB, Windows 11, CUDA 13 | Validated |
| Other RTX 50xx | Expected, untested |
| Pre-Blackwell GPUs | Not targeted; the INT8/fp16-accumulation flags are opt-in |
| Anima (Cosmos predict2) | Measured |
| SDXL / Flux / others | Not benchmarked |
| LoRAs | Strength changes validated on the Anima workflow |
| Detailers (Impact Pack) | Reference workflow ran with FaceDetailer/EyeDetailer |
| Anima Booster torch_compile | Fails; do not enable |
