# HyperSpeed V4 · Community optimization research

13 December 2026 · RTX 5060 8 GB, SM120, Windows. Experimental development branches only. No third-party node pack was installed. The local reference checkouts, API responses and images stay in ignored directories. The review covers the pinned source, up to twelve recent commits and the first page of up to 25 public issues and pull requests per repository. Counts include pull requests. A zero count describes that API response. License labels refer to the repository metadata and do not cover weights or optional dependencies.

## Source and compatibility ledger

| Reference | Pinned revision | License | Items | Relevant code, overlap and decision |
|---|---|---|---:|---|
| [hanjq17/Spectrum](https://github.com/hanjq17/Spectrum/tree/4e41f91c93ff66b045332530dd7bcb4c60eafbab) | `4e41f91c93ff66b045332530dd7bcb4c60eafbab` | MIT | 3 | src/utils/basis_utils.py and src/pipelines/flux_forward.py, ridge fit, discrete Taylor blend and evolving window. Torch 2.7.1 and Diffusers 0.34 in requirements. Pipeline integration differs from Comfy sampling. Issues 1 and 2 concern integration. Recent SGLang work does not establish Anima dispatch. |
| [Erehr/ComfyUI-Spectrum-Anima-v2](https://github.com/Erehr/ComfyUI-Spectrum-Anima-v2) | Unknown | Unverified | — | Live clone and GitHub API returned 404. Search snapshot only. The [README](https://github.com/Erehr/ComfyUI-Spectrum-Anima-v2) describes pre-head prediction, separate conditioning branches, final-step protection and full calls on shape changes. Source, history, issues, license and exact revision unverified. No code imported. |
| [sorryhyun/ComfyUI-Spectrum-KSampler](https://github.com/sorryhyun/ComfyUI-Spectrum-KSampler/tree/d8fc61f4d83cdd38a3ca73182aad6372fdf15dd5) | `d8fc61f4d83cdd38a3ca73182aad6372fdf15dd5` | MIT | 14 | feature_forecast.py _Forecaster.weights, spectrum.py SpectrumState.should_cache and release_history_after_sampling. Torch, ComfyUI patchers, model-specific adapters. Latest change bounds storage with bf16 and releases it. Issues 1 and 8 cover retained state and model_options duplication. History must cover degree plus two samples. Tail length is explicit. |
| [ruwwww/ComfyUI-Spectrum-sdxl](https://github.com/ruwwww/ComfyUI-Spectrum-sdxl/tree/b7ac6ca0b5d9333a6f19527f6b1b3dfa256cbadb) | `b7ac6ca0b5d9333a6f19527f6b1b3dfa256cbadb` | MIT | 6 | src/spectrum_node.py patch and src/forecaster.py ready. Torch UNet wrapper, floor of estimated 80% only for the auto-stop setting. Issues 1, 3, 4 and 5 flag Anima, multistep, step estimates and compilation. Added license in c6e685e. The apply_model boundary can already contain denoised estimates. Verify call location before comparing outputs. |
| [AdamNizol/ComfyUI-Anima-Enhancer](https://github.com/AdamNizol/ComfyUI-Anima-Enhancer/tree/4789ae9e96de7dc402dda4ce3e83922898d41dba) | `4789ae9e96de7dc402dda4ce3e83922898d41dba` | Unverified | 3 | anima_replay_node.py AnimaLayerReplayPatcher.patch, temporary block replay and model-function wrapper with FastChebyshevForecaster. PyTorch. Issue 3 reports slowdown. pyproject points to LICENSE but it is absent at this revision. No reuse of source. Replay would confound the forecast comparison. |
| [ruwwww/ComfyUI-SPEED](https://github.com/ruwwww/ComfyUI-SPEED/tree/13418a080c2a5d5c17f7025fc91990a9dc68bd91) | `13418a080c2a5d5c17f7025fc91990a9dc68bd91` | MIT | 8 | speed_sampler.py sample_speed, spectral_utils.py align_timestep. Rewritten in 08fc0f6. NumPy and SciPy DCT round-trip via host memory, optional wavelet and FFT paths. Issues 3 and 6 report slowdown. Segments can restart the noise generator. Measure this separately. |
| [howardhx/speed](https://github.com/howardhx/speed/tree/ca7801c9bdffe681742e9592345bcf4885959be5) | `ca7801c9bdffe681742e9592345bcf4885959be5` | MIT | 2 | comfyui/speed_sampler.py and utils.py. Scale transitions plus time alignment, SciPy, PyWavelets, Torch. Latest commit addresses FFT normalization. Issue 1 is a demonstration. No checkpoint-specific Anima calibration inferred. |
| [lonecatone23/ComfyUI_LC123_nodes](https://github.com/lonecatone23/ComfyUI_LC123_nodes/tree/056533255883e172c87595f0f5bf830262de2d45) | `056533255883e172c87595f0f5bf830262de2d45` | MIT | 20 | lc_speed_boost.py plan, shrink, grow and lc_spectrum.py apply. Matrix transforms and sigma target with final full steps. Clone-based patch with run history. The full pack pulls facexlib. Issues 13, 14 and 20 concern output metadata. Avoid installing unrelated nodes. |
| [TheLegendOfKitty/ComfyUI-AnimaTurbo](https://github.com/TheLegendOfKitty/ComfyUI-AnimaTurbo/tree/d82c6e3cfdb7f6e2f4bc65f8ab8a5828ffd91560) | `d82c6e3cfdb7f6e2f4bc65f8ab8a5828ffd91560` | Apache-2.0 | 0 | See kernel review below. Eight implementation files including CUDA. Recent commits extend packed INT4 and correct provenance. No issues returned. |
| [ELRdn/ComfyUI-Anima-VAE-Fast](https://github.com/ELRdn/ComfyUI-Anima-VAE-Fast/tree/89cd500eaabebe06a014599e929102c1df46459b) | `89cd500eaabebe06a014599e929102c1df46459b` | MIT | 0 | anima_vae_fast/eligibility.py check_static_t1_conv3d, patch.py, patch_tiled.py, patch_conv2d.py, stream_resblock.py. Torch module patching. Bias resolution fix 781e3d0 precedes production_nostream. The README reports black images with streaming. No issues returned. Keep streaming excluded. |
| [Wenaka2004/ComfyUI-AnimaAccel](https://github.com/Wenaka2004/ComfyUI-AnimaAccel/tree/27379e8cb4a8a7e3bc650a30a44d083d89de057d) | `27379e8cb4a8a7e3bc650a30a44d083d89de057d` | GPL-3.0 | 0 | __init__.py AnimaCompile.patch uses set_torch_compile_wrapper, dynamic=False, host compiler and Inductor. Downgrades graph modes on cudaMallocAsync and tries clone(disable_dynamic=True). That can change memory management. No issues returned. Compare native allocator and graphs only in separate processes with measured capture, memory and break-even. |
| [SparknightLLC/ComfyUI-INT8-Toolkit](https://github.com/SparknightLLC/ComfyUI-INT8-Toolkit/tree/e1b67d5bf3a406141d20520e4dc0ca52da26a261) | `e1b67d5bf3a406141d20520e4dc0ca52da26a261` | AGPL-3.0 | 6 | int8_fused_kernel.py triton_quantize_rowwise and triton_int8_linear_per_row, int8_lora_patching.py, quantization_policy.py. Triton kernels and custom loader. afc8d7f adds mixed modes. Issues 4–6 concern rotation, saved state and other bit widths. Do not import AGPL code into the runtime. Verify kernels rather than file dtype. |
| [DarrellThomas/comfyui-blackwell-kernels](https://github.com/DarrellThomas/comfyui-blackwell-kernels/tree/da34252afa23ed3664d5e5dc5686da0d8c8b1dcc) | `da34252afa23ed3664d5e5dc5686da0d8c8b1dcc` | MIT | 0 | python/blackwell_kernels/attention.py and csrc/attention/flash_attn_sm120a.cu. BF16 BHND, contiguous inputs and dimensions 40/64/128, Torch extension. Shape correction 061a4c3 and MSVC include fix. No issues returned. FP16 conversion and extra copies would change the workload. No backend default changed. |
| [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp/tree/786ac39b36526c7d1b880b4f5bb316d278dc7b75) | `786ac39b36526c7d1b880b4f5bb316d278dc7b75` | MIT | 25 | src/model/integrations/anima.cpp build_anima, src/runtime/sample-cache.h, examples/server/routes_sdapi.cpp and docs/models/anima.md. C++ and ggml. AnimaConditioner, AnimaRunner, WAN VAE and flow prediction. Supports separate Qwen3 and model files, including GGUF paths. 7561dcc changes VAE tile retry. Issues 2606 and 2595 concern decoder support and load failure. API maps LoRAs by path, so order equivalence needs a separate test. |

## Why these experiments differ

The [Spectrum paper](https://arxiv.org/abs/2603.01623) and [SPEED paper](https://arxiv.org/abs/2605.18736) describe separate methods. The [Spectrum thread](https://www.reddit.com/r/StableDiffusion/comments/1rvh6xs/) and [Anima enhancer discussion](https://www.reddit.com/r/StableDiffusion/comments/1rs3iuz/) supplied leads about color drift and window settings. Community throughput and subjective comparisons do not enter our timings.

* Spectrum uses a fresh state for each sampler invocation, identified by model, patcher, LoRA patch revision, UUIDs, CFG ordering, dtype, shape and consecutive schedule positions. Current default for the study is a degree-six Chebyshev fit, ridge 0.5, mixture 0.25 on the polynomial and 0.75 on the two latest observations. The latter is a comparator from the community proposal. Prior failed linear caching remains disabled. Minimum six warm steps, at least degree plus two observations, window two, no growth, last fifth protected. Indices start at zero. Degree six gives 8, 10, 12 and 14 at 20 steps, 8 and 10 at 16, none at 10. Degree eight gives 10, 12 and 14 at 20 steps. No synthetic observations enter the history. Adaptive windows need holdout error evidence.
* SPEC_OUT forecasts the raw diffusion output inside the model wrapper, before flow conversion. SPEC_HEAD captures the input of the final layer during that invocation and uses the current timestep embedding, modulation, final projection and unpatchify. It is distinct from reusing the previous denoised result in blackwell_pcache. Do not stack with TeaCache or another forward wrapper.
* The progressive sampler projects the original Gaussian onto orthonormal low DCT modes. The orthogonal high band is kept separate until expansion. Euler ancestral uses one generator across segments and the original Comfy flow integrator. Transition sigma is nearest 0.7 in the first half. Align both state and time by r / (1 + (r − 1) σ), with r the expansion ratio. Final resolution is 152 × 104 latent, 832 × 1216 decoded and 3328 × 4864 after normal postprocessing. Scales 0.75 and 0.50 use 114 × 78 and 76 × 52. Scale 1 is the original sampler. This is a heuristic transition pending empirical VAE spectral calibration. Masks, multiple frames and unsupported samplers fall back. Only the primary sampler receives the patch.

## AnimaTurbo and local dispatch

The pack imports five self-installing modules from __init__.py. The project venv has Kitchen 0.2.43 and Torch 2.12.1+cu130. The reference warp loader lists 0.2.22 and logs a warning on other versions before trying to install. Private tensor dispatch interfaces must be rechecked. Neither Triton nor SageAttention was installed in this venv.

* anima_qkv_fusion.py checks quantized projections, bias, layout, scale and weight functions. It concatenates output rows, replaces self-attention via add_object_patch, retains original projections and accounts for extra bytes. The LoRA eligibility check skips affected keys. This cannot be assumed safe for V5 native FP16 with 280 patches. Merge only after the effective LoRA stack, invalidate on ordering, strength, weights, dtype, device or patch revision changes, and measure packing cost.
* int8_shared_quant_patch.py and int8_convrot_shared_quant_patch.py cache one activation using tensor identity and version. Inference tensors lack version tracking. The ConvRot helper also relies on an invariant group size. Prefer an explicit shared input inside one QKV call with group size, layout and dtype known. Kitchen 0.2.43 routes through torch.ops.comfy_kitchen.int8_linear and can select cuBLAS, CUTLASS or dequantization. The older handler replacement is unverified.
* sage_pv_fp16_patch.py redirects attention with FP16 PV and smooth V, leaving masked calls to the original. w4a4_compile_patch.py registers a custom operation and fake output shape for Dynamo. This does not establish actual W4A4 quality. warp_fht/__init__.py builds the extension and routes by K and dtype, including INT4 paired lanes. warp_fht/convrot_warp_quantize.cu performs in-warp transforms with shuffle, reductions, packing and an explicit stream. No global shim was installed.
* [Anima INT8 discussion](https://huggingface.co/circlestone-labs/Anima/discussions/197) uses different devices. [ComfyUI issue 14595](https://github.com/Comfy-Org/ComfyUI/issues/14595) distinguishes FP8 attention GEMMs from BF16 MLP execution. These are hypotheses for local traces. NVFP4 W4A4 was not repeated.
* Local WanVAE already truncates causal weights for a single uncached frame in comfy/ops.py. The new VAE2D probe dispatches the last temporal slice to conv2d after normal casts. It uses a cloned patcher. Multi-frame and unsupported paths retain their original implementation. Tiled execution, streaming, TensorRT and custom VAE kernels require separate evaluation.

## Full PNG study on SM120

Code revisions 6b588b81a and a5375683c. All 36 prompts completed on ComfyUI 0.48.0 with Torch 2.12.1+cu130. The development fixture uses V5 Turbo, Qwen3, two unchanged benchmark LoRAs, Euler ancestral normal, CFG 4.5, 20/16/10, DynamicVRAM, face 768 and eye 512, 4x-AnimeSharp and the advanced PNG node. All 36 had one face and two eyes refined. Verify using paired_report.load, spectral_report.compare and the ignored runs under .blackwell-runs/v3/{post01,spectrum01,vae01}. Each server ran one cold request and two timed requests sequentially. Same three seeds across servers, no counterbalancing across profiles. This is a development screen, with too little data for release decisions.

Client elapsed through completion includes saving the full 3328 × 4864 image. For all 36 jobs the output file timestamp preceded completion. Subsequent history and copying to the study directory took another 0.025 s median combined, up to 0.263 s. Every PNG was reopened, hashed and checked against its own graph. No client/server gap exceeded one second on a timed pair. The older unexplained 20.65 s discrepancy was not reproduced.

Seconds by seed. Cold includes first generation inside the initialized server. IQR uses inclusive quartiles. VRAM is peak sampled total dedicated usage in MiB, including desktop, over the session. Crop column counts timed seeds with the same refinement dimensions as PNG1. The medians describe individual arms. Only matched pairs enter comparisons grouped by workload in spectral_report. Matching dimensions alone does not prove the same pixels were refined.

| Profile | Cold 70300 | 70301 | 70302 | Median | IQR | VRAM | Matched sizes | K scheduling or dispatch |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| PNG1 control |43.107|32.161|31.410|31.785|0.376|7669|2/2|20 scheduled|
| BLEND |38.551|33.417|31.514|32.466|0.951|7569|2/2|6 C++ tiles|
| PNG4 |38.205|31.694|33.897|32.796|1.102|7601|2/2|4 stripes|
| KV64 |37.774|31.920|33.503|32.711|0.792|7558|2/2|133 hits, 427 misses|
| SAM1 |38.535|31.233|32.505|31.869|0.636|7513|2/2|1 eye encode, 1 hit|
| VAE2D |39.805|33.310|30.765|32.038|1.273|7593|2/2|3 encodes, 4 decodes|
| PCACHE_K |40.136|31.293|32.231|31.762|0.469|7529|2/2|20 full, no reuse|
| TEA_K |37.016|29.830|29.952|29.891|0.061|7654|2/2|Booster K threshold 0.20, count unknown|
| SPEC_OUT |35.787|29.530|31.867|30.699|1.169|7617|1/2|16 full, 4 output forecasts|
| SPEC_HEAD |37.626|29.477|29.652|29.564|0.088|7549|0/2|16 full, 4 pre-head forecasts|
| SPEED75 |35.759|29.728|29.172|29.450|0.278|7646|0/2|10 low, 10 full|
| SPEED50 |34.831|27.601|27.105|27.353|0.248|7631|0/2|10 low, 10 full|

* PNG1 node medians were K 12.100 s, base decode 0.338 s, face 11.073 s, eyes 4.485 s, upscale 3.084 s and save 0.699 s. Detailer totals include detection, masks, VAE, sampling and composition. They cannot isolate the user's estimated 9.33 s. Peak temperature in these sessions was 67 °C.
* BLEND, PNG4, KV64 and SAM1 each changed zero of 97,124,352 tested RGB channels relative to PNG1 across the two timed seeds. Observed pixel E0 only. File bytes can differ with metadata and compression. Clang startup was 0.502 s. BLEND cut 0.239 s from node 19 and PNG4 cut 0.081 s from save, but neither improved the total median. KV64 used up to 60,817,408 cache bytes and K rose 0.251 s. SAM1 eye time rose 0.012 s. Keep these opt-in.
* The CPU SAM replay in v4/sam01.log checked selected masks per box and final combined masks on 441 (warm), 442 (two eyes, 15.299 to 7.676 s) and 448 (one eye, 7.834 to 7.716 s). GPU integration verifies counts, hits and final RGB. No cross-image or cross-stage reuse. CPU timings do not predict CUDA savings.
* PCACHE_K preserved RGB because every eligible skip was rejected. TEA_K changed 34,856,321 channels. Its private implementation gives no trustworthy full-forward count. The two forecasts saved four block-stack evaluations each at indices 8, 10, 12 and 14. Their history cost was 8,093,696 bytes for output and 258,998,272 for hidden. DCT switched at sigma 0.730974, aligned to 0.783682 and 0.844581 respectively. K time changed by −2.199 s for hidden, −2.587 s for 0.75 and −4.209 s for 0.50. With different crop sizes these are alternative strategies. No combined predictors or modified Detailer samplers.
* VAE2D changed 19,166,997 final channels, maximum absolute differences 234 and 248. A tiny intermediate change can cause downstream divergence. No intermediate equivalence claim. Median total rose 0.252 s despite a 0.029 s reduction at base decode. Reject this implementation for an E0 release.

### Synchronized VAE screen

The separate vae_detail01 run sampled one warmup and one measured image per path. The extra synchronization excludes all four jobs from speed comparisons. Seed 70301 took 0.38953 s in the three WanVAE encodes and 0.74934 s in four decodes. VAE2D took 0.38978 s and 0.72189 s. Sampled VRAM reached 7744 and 7760 MiB. The observed decode difference is too small to justify ignoring output differences. No streaming, tiling or VAE TensorRT result is claimed.

### Visual review

Compared decoded RGB at full resolution, fixed reference crops, output detector boxes, composition thumbnails, image statistics and side-by-side contact sheets of the synthetic winter portrait. Use spectral_quality.py with the verified PNG1 directory and candidates. In the table each cell lists 70301 then 70302. Fixed eye is the lower SSIM of the two full-resolution reference eye crops. IoU is the worst reference match, with zero for a missing match. Saturation is the difference of mean HSV S on a 0–255 scale.

| Arm | Composition SSIM | Fixed eye | Eye IoU | Saturation change |
|---|---|---|---|---|
| SPEC_OUT |0.970 / 0.963|0.443 / 0.702|0.899 / 0.930|−3.76 / −2.89|
| SPEC_HEAD |0.970 / 0.961|0.454 / 0.729|0.904 / 0.929|−1.19 / +1.32|
| SPEED75 |0.808 / 0.375|0.175 / 0.161|0.422 / 0.077|−0.17 / −32.46|
| SPEED50 |0.444 / 0.282|0.146 / 0.164|0.000 / 0.000|+4.89 / −31.43|
| PCACHE_K |1 / 1|1 / 1|1 / 1|0 / 0|
| TEA_K |0.999 / 0.999|0.850 / 0.883|0.962 / 0.983|−0.05 / −0.04|
| VAE2D |0.999 / 1.000|0.853 / 0.887|0.926 / 0.986|−0.08 / +0.01|

The progressive arms preserve a green-eyed winter portrait but change head angle, crop, coat details and background. At 0.50 the first portrait is framed wider. On 70302 both scales turn a frontal view into a three-quarter view. Low fixed-eye similarity therefore measures displacement as well as appearance. Reject both as transparent accelerators. Keep them as E3 alternatives only. The forecasts preserve the broad composition but alter coat fasteners, hair and eye highlights. The pre-head fit had smaller saturation drift here at 32 times the history cost. TeaCache K alone stayed closest visually among active caches. Small iris and reflection changes remain. No result clears E2. These portraits cannot establish hand quality, broad prompt fidelity, stable diversity or unseen-seed behavior.

### QKV and MLP kernel evidence

Projection probe 2865d3f98 used real V5 block 0 weights and synthetic FP16 activations seeded with 4619, with no LoRAs. CUDA events cover per-call activation quantization. Each cell shows median / inclusive IQR in milliseconds across seven groups of five calls after three warmups. Packed weights, BF16 input conversion, verification and profiler overhead are outside timing. FP16 uses the process default accumulation. The microprobe does not represent the BALANCED end-to-end precision policy.

| Rows and projection | FP16 | BF16 | Kitchen W8A8 | E4M3 | W4A8 |
|---|---|---|---|---|---|
|960 QKV fused|0.563 / .009|0.558 / .002|0.230 / .001|0.412 / .016|0.446 / .007|
|7904 QKV fused|4.531 / .043|4.533 / .010|1.481 / .002|3.579 / .014|1.548 / .011|
|960 up|0.751 / .005|0.747 / .005|0.282 / .002|0.512 / .012|0.506 / .022|
|7904 up|6.102 / .032|6.027 / .004|1.904 / .012|4.320 / .008|1.986 / .009|
|960 down|0.745 / .005|0.743 / .006|0.484 / .011|0.978 / .013|0.513 / .009|
|7904 down|6.029 / .049|5.989 / .006|2.315 / .045|8.212 / .010|2.422 / .006|

At 7904 rows the three separate FP16 projections took 4.565 ms versus 4.531 fused. W8A8 took 2.023 ms separate versus 1.481 fused. Profiler counted three row quantizers, three CUTLASS INT8 GEMMs and three memsets for separate INT8. Fused INT8 had one quantizer and one GEMM, with 108 MiB of transient plus output storage. Corresponding FP16 storage was 92 MiB. Layout after concatenation was row-major with strides 6144 and 1. Output concatenation in the verifier is excluded from split timings. First 960-row QKV preparation cost 0.960 ms FP16, 0.594 ms BF16, 38.367 ms W8A8, 42.943 ms FP8 and 3397.8 ms W4A8 in a new process. Later packing is much cheaper. Do not assume a fixed amortization period.

All 36 valid outputs were finite. Relative L2 against separate FP16 was 0 for fused FP16, 0.0027–0.0029 BF16, 0.0209–0.0293 W8A8, about 0.0375 FP8 and 0.073 W4A8. The initial six W4A8 cases failed due to argument order. Kitchen returns correction before codebook and consumes them in reverse order. The corrected --w4-only rerun confirmed INT4 to INT8 unpacking and CUTLASS INT8 GEMMs. Both proj01.jsonl and proj02.jsonl remain local. No automatic precision dispatcher was enabled.

### One-block integration and Native UI

Revision ac9cec150 applies one additional experimental node to the primary model branch only. Block 0 uses Comfy's cast and offload context to materialize the three effective LoRA projections in Q, K, V order. A sampler-local 12,607,488-byte pack is keyed on patcher identity, patch revision, layer, input shape, dtype and device. Unsupported calls use the original projection. The pack is released even on exceptions. The current upstream normalization, RoPE and attention path is retained.

The qkv01 cold profile captured one row quantization kernel and one CUTLASS INT8 GEMM on an actual 7904-row tensor. Relative L2 was 0.009729 against that call's FP16 projections with the 280-patch stack loaded. Each image used one pack over 20 calls with zero bypass. The cold 37.398 s includes the diagnostic. The two timed jobs took 31.324 and 31.421 s, median 31.372 s and IQR 0.048 s. Peak sampled VRAM was 7655 MiB. Both pairs retained one face, two eyes and crop dimensions. The median K delta was −0.173 s. Total delta −0.413 s with IQR 0.424 s is inconclusive. The two PNGs differed from control in 63,908,819 RGB channels. Composition SSIM was 0.986 and 0.979. The lowest fixed-eye SSIM was 0.792 and 0.560. Eye highlights and iris lines changed, especially in 70302. E3. Keep other blocks at original precision. Verify different LoRA revisions on GPU before wider use.

The separate experimental/native-ui-rust branch at e86f22939 built both release executables. The Rust client sent 70300 and 70301 to ComfyUI and recovered the full synthetic workflow with PNG SHA-256 identical to both Python controls. The optional sd.cpp action uses /sdapi/v1/options and /sdapi/v1/txt2img on loopback. Its simulated endpoint validated payload mapping, rejection cases and exact PNG preservation. Actual sd-server generation, Windows CUDA build, Qwen3 and WanVAE selection, LoRA order, attention and GPU memory behavior remain untested. See NATIVE-UI-BENCHMARKS.md in the other worktree.

### Earlier evidence preserved

The historical two-eye 20/16/10 medians of 36.226 s BALANCED, 32.235 s protected cache and 26.073 s HYPERSPEED belong to the V3 runs. The user's 28.92 s had one face and one eye. V4 does not use it as a two-eye baseline. The previous PNG1 and uint8 evidence remains in HYPERSPEED-V3-REPORT.md. Do not pool the old inverted-prompt experiments with these runs. No changes to user workflows, production defaults or main.

## Sampling strategies with unseen seeds

The BALANCED runner preserved the original compression setting, graph, LoRAs, main sampler, scheduler, detectors and dimensions. The reference01 server warmed on 71400 (50.221 s). Its measured order was reference 71401, daily 71402, daily 71401, reference 71402. The separate short01 server warmed on 71400 (33.989 s) and then ran 71401 and 71402. All eight PNGs passed graph, seed, completion and refinement checks. One face and two eyes each. Peak sampled GPU memory was 7635 MiB for the paired server and 7596 MiB for the short server.

| Steps | 71401 s | 71402 s | Median s | IQR s | Status |
|---|---:|---:|---:|---:|---|
|30/24/16|45.121|45.788|45.454|0.334|Reference|
|20/16/10|32.186|33.007|32.596|0.411|Daily candidate E3|
|16/12/8|27.227|27.854|27.540|0.314|Alternative E3|

The paired daily difference was −12.858 s median. All four comparisons to the reference changed crop dimensions. The reduction in scheduled evaluations and the crop changes belong to the strategy. Do not book them as kernel acceleration. The two other schedules preserve the winter setting, green eyes, short brown hair and navy coat in this small visual review. Hairstyle, garment seams, collar, iris reflections, subject position and lighting changed. The daily saturation differences were +5.54 and +4.40. The shorter arm reached +14.91 and +23.14. Composition thumbnail SSIM was 0.668 / 0.713 daily and 0.555 / 0.602 shorter. Fixed-eye SSIM is dominated by displacement here. These scores do not judge aesthetics. No stable sub-30 claim or equivalence. Full images and eye panels remain local in v4/sampling01 with separate labels for control, candidate and BALANCED.

## Reproduction

Use Python from the project environment, the existing isolated runtime, owner check and GPU guard. Inspect competing workloads before each run. Keep the originals and change the run names on any future measurement. Commands below describe the completed trials. Output directories must be new. Only the synthetic reference is used. Never publish generated graphs or images.

```text
paired_v2.py post01 --daily --profiles PNG1 BLEND PNG4 KV64 --seeds 70300 70301 70302
paired_v2.py spectrum01 --daily --profiles SAM1 SPEC_OUT SPEC_HEAD SPEED75 SPEED50 PCACHE_K TEA_K --seeds 70300 70301 70302
paired_v2.py vae01 --daily --profiles VAE2D --seeds 70300 70301 70302
paired_v2.py vae_detail01 --daily --instrument --profiles PNG1 VAE2D --seeds 70300 70301
paired_v2.py qkv01 --daily --profiles W8QKV --seeds 70300 70301 70302
paired_v2.py reference01 --profiles BALANCED --compare daily --seeds 71400 71401 71402
paired_v2.py short01 --profiles BALANCED --steps 16 12 8 --seeds 71400 71401 71402
```

Scripts live under benchmarks/blackwell. Runner outputs are under .blackwell-runs/v3. Run spectral_report.py with post01/PNG1, one candidate directory and a new JSON path. Run spectral_quality.py with the same control, a new output directory and the candidates. Use sampling_review.py with reference01/BALANCED, short01/BALANCED and a new directory. Keep diagnostics out of medians. Graph replacement, missing images, incomplete crops, unexpected dispatch and ambiguous completions invalidate comparisons.

### Cost model

These are node medians in seconds. Only reference01 and its daily arm alternate on the same server. Other rows are independent screens. The save stage uses the fixture's original PNG settings in the first three rows and level 1 in the remaining rows.

| Study | K | Decode | Face | Eyes | RRDB | Save | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
|30/24/16|17.522|0.325|15.199|6.722|2.860|2.820|0.006|
|20/16/10|11.706|0.319|10.590|4.277|2.867|2.832|0.007|
|16/12/8|9.558|0.327|8.160|3.703|2.858|2.927|0.008|
|PNG1 control|12.100|0.338|11.073|4.485|3.084|0.699|0.006|
|SPEC_HEAD|9.901|0.334|11.075|4.582|2.898|0.767|0.007|
|SPEED50|7.892|0.326|10.975|4.473|2.901|0.778|0.008|
|TEA_K|11.138|0.330|10.797|4.014|2.854|0.751|0.007|
|W8QKV|11.928|0.328|10.842|4.613|2.908|0.746|0.008|

On the PNG1 workload the two Detailer nodes alone cost 15.558 s. Holding the other measured costs constant, 10 s leaves 5.873 s for K plus both Detailers, versus 27.658 s observed. This budget highlights the importance of small-crop work. It is conditional on this hardware, graph and seed pair. Do not add isolated deltas from different rows to forecast a combined speedup.

## RRDB TensorRT on an independent stream

Run native03 via paired_v2.py --daily --profiles TRT_STREAM HYPERSPEED --seeds 70300 70301 70302. Use native_report.py with the native03 folder and --trt TRT_STREAM. Exclude the interrupted native02. Both native03 arms had the same K 0.20 and face 0.25 TeaCache settings, no eye cache and PNG level 1. All six completed images had one face and two refined eyes. Both warm pairs matched crop dimensions. The verifier checked each full PNG, hashes, graph equality except for the upscaler, six tiles, build count and absence of fallback.

| Arm | Cold s | 70301 s | 70302 s | Median s | IQR s | RRDB median s | RRDB IQR s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|HYPERSPEED|30.524|24.117|23.968|24.043|0.074|2.856|0.004|7599|
|TRT_STREAM|140.484|23.129|23.319|23.224|0.095|1.932|0.008|7634|

TensorRT 10.16.1.11 built the 23-block RRDB trunk in 104.639 s, load 2.001 s, 646 layers, 79,458,540 engine bytes. Execution used a separate CUDA stream and persistent in-process context with 352,321,536 bytes of aligned user-managed workspace shared by the six tiles. The workspace was released after synchronization for each image. It did not stay allocated between prompts. No serialized plan was reused. Temperature reached 63 °C for TRT and 66 °C for its control.

The warm RRDB node decreased by 0.924 s median, total by 0.819 s. Saving 0.924 s per upscale would require 114 warm images to offset builder time alone or 119 to offset the observed 109.818 s cold RRDB premium. Using total elapsed instead gives about 135 warm images after the cold request. These are estimates from two warm pairs. The trial changes stream and memory management together. It cannot isolate their individual effects. Do not use this path for a short session without a validated reuse strategy.

Relative to the HYPERSPEED control the two TRT outputs had RGB MAE 0.01509 and 0.01459 code levels. Of 97,124,352 channels, 1,441,288 changed and only one exceeded one level, with maximum error two. This misses exact E0. No general E1 claim. Against PNG1, both HYPERSPEED and TRT_STREAM retained composition thumbnail SSIM near 0.999 yet fixed-eye SSIM fell to 0.629. The visual review shows altered iris contours and reflections in both arms relative to PNG1. Investigate upstream face caching before promoting either arm. The fastest warm median remains experimental E3.

## Full-trajectory forecast diagnostic

Code 9dfeb7f8c. Run paired_v2.py teacher01 --daily --profiles SPEC_TRACE --seeds 70300 70301 70302. For each of the 20 calls the backend computed the full model output. From index 8 onward it scored the degree-six prediction from the last eight true observations and a last-output hold against that same step's true raw model output. The hidden prediction passed through the current output head. Only the full output reached the sampler. Diagnostic history reached 267,091,968 bytes. Sampled VRAM peaked at 7628 MiB. Both timed-seed RGB results exactly matched PNG1. Exclude diagnostic times from all speed claims.

Median relative L2 of the raw model output, before flow conversion. Lower is closer on this metric.

| Seed and indices | Direct forecast | Pre-head forecast | Hold last raw output |
|---|---:|---:|---:|
|70301 · 8,10,12,14|0.63906|0.66289|0.50225|
|70302 · 8,10,12,14|0.62748|0.65070|0.49471|
|70301 · 16–19|0.92947|1.00978|0.73073|
|70302 · 16–19|0.91614|0.99602|0.71965|

Holding the last raw output had lower error at all 24 scored seed-step combinations. This comparator differs from blackwell_pcache's denoised estimate and is not a production recommendation. The pre-head variant had slightly better saturation retention in the rollout yet higher one-step error. Keep the last fifth protected. Reject wider automatic skips for this configuration. An adaptive schedule needs a cheap causal error estimate tested on unseen seeds. The measured error at the current step requires a full evaluation and cannot be counted as a saved forward. No degree-eight rollout, combined prediction or VAE calibration is approved.

## Verification and limits

Across post01, spectrum01, vae01, vae_detail01, qkv01, rust_v4_01, reference01, short01, native03 and teacher01, 62 records matched 62 saved full PNGs. All 62 reported one face and two refined eyes. This includes cold and instrumented jobs, repeated controls and transport checks. It is not a sample of 62 independent seeds. The engine regression suite passed 171 tests with the native compositor enabled. The GPU lock and the isolated listener on 8190 were gone after completion. No community packages were installed.

Next prioritize the iris gate using the same fixed face and eye crops with and without face cache. Validate the TRT upscaler separately on PNG1 controls from a second synthetic prompt family. Keep exact output reference files and measure build amortization before storing any engine. Dynamic shape compile comparisons, independent attention backends, VAE band calibration, GPU tests of changed LoRA stacks, two-eye batching and real sd.cpp inference remain open.
