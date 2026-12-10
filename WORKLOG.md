# Work log

## 2026-12-10

- Queried the Ludy vault and verified the existing ComfyUI model locations
  against the underlying files.
- Cloned the official repository to D:\projetos\comfyui, marked the upstream
  base and created a separate baseline worktree.
- Built an isolated CUDA runtime and found local Anima, XL and LoRA assets.
- Implemented repeatable API workflow execution and collection of stage CUDA
  events, progress, PyTorch memory, DXGI, NVML, RAM and pixel hashes.
- A first Anima workflow rendered end to end. Its node registry initialization
  was incomplete in headless mode. Subsequent measurements use a PromptServer
  instance and the normal startup hooks.
