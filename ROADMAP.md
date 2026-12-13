# Roadmap

## V4 priorities · 13 December 2026

1. Compare unseen portraits and fixed eye crops with PNG1 and TeaCache K alone. Preserve the original 30/24/16 and daily 20/16/10 presets. Keep E3 strategies separate. Monitor landmarks, iris hue, highlight shape, edges, saturation and both refinements.
2. Calibrate the DCT transition on paired full and reduced WanVAE encodes. Estimate per-band energy, fit on development seeds only and hold out a second prompt family. Test stricter forecast tails and adaptive rejection before any combined run.
3. Check effective LoRA revision changes and peak allocations on the one-layer W8A8 path. Investigate shared activation quantization and ConvRot only if a wider test justifies their costs. Compare graph capture, native allocator and cudaMallocAsync in isolated processes. Keep DynamicVRAM unchanged in controls.
4. Benchmark TRT_STREAM with a persistent workspace, then evaluate noise-preserving eye batching and per-shape attention. Keep unstable VAE streaming excluded. No defaults change without a complete quality review and repeatable wall-time reduction.
5. Continue the Rust frontend on its separate branch. Validate a real frontend round trip and benchmark windows against Brave and WebView2. Validate real sd.cpp V5 base loading with Qwen3, WanVAE and the ordered adapter stack before expanding the backend.


## V3 priorities · 2026-12-13

1. Compare reference and daily sampling in one server, then screen individual K, Face and Eye changes. Keep detector counts, crop sizes and incomplete refinements visible.
2. Recheck the integrated 23-block RRDB with a non-default stream and a temporary PyTorch workspace. The first integration regressed despite isolated speedups.
3. Review iris contours, masks and visual changes on fresh seeds before considering an opt-in cache. The 10 s goal remains experimental.
4. Continue [Native UI](https://github.com/Luudzy/ComfyUI-Blackwell/blob/experimental/native-ui-rust/NATIVE-UI-ROADMAP.md) independently. Recheck process-tree counters in comparable windows and run the V5 API graph from the Rust client.


## v0.2.0 - Blackwell Extreme (experimental)
Targets are goals, not guarantees. Baseline 43.4-43.9 s on the reference Anima workflow.

- FP8 end-to-end (E4M3/E5M2) on full workflow, paired against BF16/FP16.
- NVFP4 on SM120: separate storage vs. dequant vs. native GEMM; selective layers.
- Selective torch.compile (find root cause of the shape error seen with Anima Booster).
- Selective CUDA Graphs.
- Preview engine (only if the 13 MB PNG preview is confirmed as a UI bottleneck).
- EXTREME and LOW VRAM profiles, only after the components above are validated.
- Other models (SDXL/Illustrious/Flux) benchmarks.
- Upstream sync routine, see docs/UPSTREAM-SYNC.md.

## v0.2 status (2026-12-11)
Done: Kitchen audit, simulator, sensitivity tooling, precision policy. In progress: full sensitivity sweep. Next: candidate selection, ConvRot/W4A8 trials, mixed precision, adaptive dispatch, EXTREME and LOW VRAM profiles (experimental only).

## V2 priorities after conditioning correction

1. Require per-seed PNG metadata, successful prompt status, verified crop counts and alternating warm measurements. Repeat the pilot in reverse order, then a separate unseen holdout of at least five seeds.
2. Check the 23-block TensorRT trunk with variable edge tiles, exact output dimensions and final pixel errors. Test representative DiT and VAE components separately. Measure engine construction and memory before integration.
3. Evaluate bounded feature reuse separately in each sampler. Measure drift and fallback on near-threshold detector cases. Keep fewer-step strategies separate from equivalent inference.
4. Promote no profile from micros or mixed crop counts. Keep QUALITY and BALANCED stable. HYPERSPEED, EXTREME and LOW VRAM require evidence before default changes.

## V3 validation sequence

1. Complete the counterbalanced reference study when the GPU is exclusive, then test the managed TensorRT stream. Use fresh run names and retain rejected rows.
2. Measure BLEND, PNG4 and KV64 against PNG1 separately with actual dispatch, crop and pixel checks. Include all PROTECTED attempts in wall time.
3. Keep front-facing retries opt-in. Select unseen holdouts after inspecting the full-frame images and both eyes.
4. On the separate native branch compare the Rust window, WebView2 and Brave on the same backend. CPU client-only results cannot settle the window comparison.
