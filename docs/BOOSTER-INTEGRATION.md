# Anima Booster integration notes

Anima Booster (BSS) is a third-party custom node with its own copyright; it is not part of this repository and none of its code is copied here. This page records only how it interacts with Blackwell Edition, from reading the installed node.

## What it does
- Loader nodes call `comfy.sd.load_diffusion_model(path, model_options={})` (default dtype, same as UNETLoader), then patch `model.extra_conds` so text embeddings are preprocessed.
- Optional SageAttention: registers its own router in `model_options["transformer_options"]["optimized_attention_override"]`. This **replaces the attention selected by ComfyUI**, including Kitchen INT8 attention enabled by `--use-ck-attention` (BALANCED).
- Optional `torch.compile` per block through `set_torch_compile_wrapper`. Kitchen kernels use `__dlpack__`, which Dynamo cannot trace (see PERFORMANCE.md), so compile and Kitchen paths conflict.
- Optional TeaCache: skips model evaluations at some steps, which changes the step schedule. Any precision rule based on `step_fraction` must account for skipped steps.

## What the daily workflow uses
Loader with SageAttention `disabled` and `torch_compile` off, so only the `extra_conds` patch is active: ComfyUI's attention selection (and BALANCED flags) still apply. This is the configuration to benchmark. Any other Booster setting needs its own baseline.

## Rules for the precision engine
1. Do not assume the Booster is inactive: when `optimized_attention_override` is set, report that the engine's attention choice is overridden.
2. Weight-level changes (quantized linears) must be applied through the ModelPatcher so LoRA patches, which are applied after load, still see the original weights or a requantize path. A quantized weight must never be reused after a LoRA strength change.
3. With `torch_compile` on, quantized Kitchen linears are expected to graph-break; keep them disabled in that case until proven otherwise.

## Benchmarking the real workflow
`benchmarks/blackwell/make_daily_workflow.py` converts a saved UI workflow into API format with neutral prompts and LoRA names given on the command line (no private names or prompts are stored). Structure measured: Booster loader, 2 LoRAs, KSampler 832x1216 / 30 steps / cfg 4.5 / euler_ancestral, FaceDetailer (768, 24 steps), EyeDetailer (512, 16 steps), 4x upscale model. Checkpoint: One obsession_animaV5turbo (28 blocks, FP16 weights).
