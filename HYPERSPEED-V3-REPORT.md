# HyperSpeed V3 measurements

## BALANCED observations supplied by the user, 2026-12-13

These are user timings on the RTX 5060 8 GB. The seed list and saved outputs were not supplied. Keep them separate from automated pilot data.

| Workload | Total elapsed seconds |
|---|---|
| First render including loading | 68.45 |
| Six original warm renders | 41.89, 38.47, 39.38, 42.78, 42.37, 40.49 |
| Two reduced renders | 31.32, 28.92 |

The six-run arithmetic mean is 40.8967 s. The 28.92 s observation used 20 / 16 / 10 steps with **one face and one eye** refined. Estimated sampling contributions were 12.27, 5.90 and 1.42 s. Subtracting these leaves 9.33 s. This includes all unassigned time. The distribution of that residual and the quality relative to 30 / 24 / 16 remain open. The two-eye target is a separate stratum.

The user reported V5 Turbo FP16 with 28 blocks, 3988 MB staged, 280 LoRA patches, Qwen3 0.6B, WanVAE and 4x-AnimeSharp. Anima Booster 1.3.0, Impact 9.5, Subpack 1.3.6, FP16 accumulation, Kitchen attention, DynamicVRAM, cudaMallocAsync, two offload streams and 13054 MB pinned memory. Loading blackwell_pcache or blackwell_sage3_exp does not establish dispatch. Installed Python 3.13.12, torch 2.12.1+cu130, ComfyUI 0.48.0, Kitchen 0.2.43, AIMDO 0.6.2 and frontend 1.61.17. Triton and SageAttention packages were absent from the main venv.

## Recovered native experiment

The interrupted interactive session left a complete [23-block RRDB run](benchmarks/blackwell/results/rrdb_trunk_v2.json). The probe used one corrected diagnostic image before eye refinement. Three alternated warm repetitions per path include all six tiles, accumulation, the global skip and final upsampling to 3328×4864. Median eager 2.6157 s and TensorRT 1.6257 s. Engine build 120.18 s, load 1.80 s and context 336 MiB. Maximum rounded channel error was one code value. This is a stage measurement on one input. It excludes the rest of generation and PNG. Further validation is required before enabling it.

## Timing incident

In pilot01 BALANCED 60201, server 62.84 s versus client 83.494 s. The file mtime preceded the client's local PNG copy by 20.68 s. A 21.41 s gap in the client's 1 Hz resource monitor overlaps this interval. No browser participated. The records cannot distinguish event-loop delay, transport, client scheduling or an OS stall. Exclude this pair from speed estimates.

## Daily screen 01 · RTX 5060 · E3

Run paired_v2.py daily01 --daily --profiles BALANCED GUARD_KF HYPERSPEED --seeds 70300 70301 70302 using the audited V5 fixture. Use --source benchmarks/blackwell/v5-reference.json --loras A B with the two local benchmark LoRA filenames on a new checkout. Each profile ran on its own loopback server, one discarded warmup, identical order. This first screen is order-confounded. No holdout or stability claim. [Paired evidence and regional measurements](benchmarks/blackwell/results/v3_daily01.json).

| Profile | 70301 | 70302 | Median | K | VAE decode | Face | Eyes | 4× | Save |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BALANCED | 36.049 | 36.403 | 36.226 | 13.08 | 0.35 | 11.88 | 4.83 | 3.10 | 2.97 |
| Guard K + Face | 32.325 | 32.144 | 32.235 | 13.05 | 0.35 | 8.12 | 4.44 | 3.08 | 3.19 |
| TeaCache K 0.20 Face 0.25 + PNG 1 | 25.977 | 26.169 | 26.073 | 12.40 | 0.35 | 4.83 | 4.52 | 3.11 | 0.85 |

Seconds from POST to terminal execution event, after full PNG save. Client verification and download recorded separately. Stages are WebSocket intervals, with nested sampling inside each Detailer. One face and **two eyes** for every row. Temperature reached 65 °C. Maximum observed device use 7579 MiB. No timing exclusion by the 1 s client/server gate. An instrumented run is tracked separately.

Guard telemetry showed 20 full K evaluations with 14 refusals, and 10 full plus 6 reused Face evaluations for both seeds and warmup. No Eye cache. The TeaCache path also changes compression so the difference cannot be assigned entirely to caching. Visual review at native scale found green eyes in all columns. Guard changed highlight shapes. TeaCache changed the ink contour inside the iris on 70302 and highlights on both seeds. On 70301 its regional eye SSIM fell as low as 0.641 despite 0.984 at quarter scale. No prompt, style, hand or diversity approval from two samples. Compare against 30/24/16 separately.

## Diagnostic 01 · synchronized execution

Run paired_v2.py detail01 --daily --instrument --profiles BALANCED --seeds 70300 70301 70302. Aggregate with stage_report.py .blackwell-runs/v3/detail01/BALANCED. [Exclusive timers](benchmarks/blackwell/results/v3_detail01.json) subtract nested children. The following totals cover one face and two eyes. Synchronizations perturb timing. Exclude these runs from throughput rankings.

| Seconds | 70301 | 70302 |
|---|---:|---:|
| Four inner sampler calls | 25.583 | 25.105 |
| Total outside those calls | 9.577 | 9.652 |
| Image encoding | 2.758 | 2.797 |
| Tiled upscale | 2.753 | 2.861 |
| Four VAE decodes and three encodes | 1.230 | 1.197 |
| SAM including prediction and mask combine | 1.197 | 1.185 |
| Two bounding box inferences | 0.050 | 0.052 |
| CFG and wrapper overhead | 0.602 | 0.600 |
| Resize and remaining enhance_detail | 0.281 | 0.211 |
| Unassigned | 0.704 | 0.748 |

Garbage collection overlapped these calls by at least 31 and 26 ms in the observed interval. Do not add it again. The first VAE decode during warmup took 15.42 s, then 0.31 s on 70301. Warm prompts reused text conditioning. No separate attribution yet for individual transfers, compositor, file writes, preview, WebSocket or executor. The user's 9.33 s remains a separate estimate.

## Model and runtime boundaries

The [official Anima card](https://huggingface.co/circlestone-labs/Anima) describes distilled Turbo at CFG 1 with 8–12 steps. The local One obsession V5 Turbo has 685 tensor entries and no safetensors metadata identifying derivation. The runtime reports 28 blocks and a flow model. These facts do not establish identity with official Turbo. Keep low CFG and few-step experiments separate.

The [Triton-Windows version table](https://github.com/triton-lang/triton-windows) pairs PyTorch 2.12 with Triton 3.7. The existing experimental environment has 2.14.1 and 3.8.0.post29, so it cannot isolate the attention backend effect for 2.12.1. [SageAttention 3 build requirements](https://github.com/thu-ml/SageAttention/blob/main/sageattention3_blackwell/setup.py) alone do not validate dispatch on this runtime. [NVIDIA lists Blackwell 12.0 for RTX](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/installing-tensorrt-rtx/prerequisites.html). All measured engines here use TensorRT CUDA 13 bindings 10.16.1.11. TensorRT for RTX remains unmeasured.

## Native 01 · first integrated TensorRT test

Run paired_v2.py native01 --daily --profiles TRT_KF HYPERSPEED PNG1 BALANCED --seeds 70300 70302 70301. Analyze with native_report.py .blackwell-runs/v3/native01. The optional node is enabled only in the isolated runner. It requires TensorRT CUDA 13 bindings and libraries in .blackwell-runs/v2/trt-10.16.1. It builds from the resident 23-block RRDB, keys the engine to model and patch identity, and never reads serialized plans. Six tiles must dispatch with no fallback for every valid row. Release the context after every image for this first variant. [Evidence](benchmarks/blackwell/results/v3_native01.json).

| 20/16/10, one face, two eyes | Median end to end | Upscale node | Save node | Device peak MiB |
|---|---:|---:|---:|---:|
| BALANCED | 35.960 | 3.274 | 3.034 | 7480 |
| PNG 1 only | 31.861 | 2.902 | 0.849 | 7629 |
| TeaCache KF with PNG 1 | 26.108 | 2.896 | 0.846 | 7612 |
| Same plus TensorRT | 25.676 | 4.213 | 0.737 | 7831 |

- PNG 1 saved 2.123 and 2.247 s in the save node. E0 on both decoded images, each with 48,562,176 RGB values compared, metadata keys intact and prompt checked against its own graph. Files grew from 11.80 to 14.14 MB and 12.34 to 14.67 MB. Other intervals moved, so do not attribute the full delta to compression.
- TRT_KF is rejected for speed in its initial form. Build 102.30 s, load 1.97 s, total first render 154.84 s. The two warm totals were 26.043 and 25.309 s, but the upscale itself regressed 1.381 and 1.253 s against the same graph with PyTorch. Faster sampling elsewhere cannot establish an upscale improvement. One channel in 70302 changed by two codes, the rest by at most one. This differs from the isolated image. E3.
- Temperature peaked at 67 °C. Timing order reversed relative to daily01. The pilots reused development seeds. A strict holdout remains outstanding.
- The [TensorRT execution context documentation](https://docs.nvidia.com/deeplearning/tensorrt/latest/_static/python-api/infer/Core/ExecutionContext.html) and a runtime warning identify possible synchronization on the default stream. TRT_STREAM tests a separate stream with explicit dependencies and a persistent context whose 256-byte aligned workspace is released after GPU completion. Keep this separate from the first trial.

## Sampling study runner

The high-quality reference remains 30/24/16. The daily schedule uses 20/16/10. For both schedules keep the fixture's K Euler ancestral, normal, CFG 4.5, Face 768 and Eye 512. Pass --compare daily --profiles BALANCED --seeds 71400 71401 71402 to paired_v2.py with a new run name. This schedules a warmup followed by control on 71401, candidate on 71402, candidate on 71401, control on 71402 in one server. Review with sampling_v3.py pointing to the BALANCED folder, then perceptual_gate.py on the control and candidate subdirectories. Verify actual saved graphs and counts before comparing.

For later two-arm trials use a single --compare option such as k=18, face=14, eye=8, sampler=euler or scheduler=simple. These compare a single change with the daily strategy. The turbo=8, turbo=10 and turbo=12 options explicitly combine lower CFG and fewer K steps as a separate strategy. Evaluate only promising variants on untouched seeds after visual review. A clean replay validator and planner test do not constitute a GPU result.

## Contention incident

The second TensorRT experiment native02 began its first warmup before an unrelated game started using the GPU. Windows reported concurrent activity from the game and the benchmark server. Only the isolated server was stopped. No completed prompt or compiled engine exists for native02. Keep its partial trace locally and exclude the run. The paired runner now checks Windows dedicated-memory counters before work and during monitoring. A foreign process with at least 768 MiB will stop the benchmark. This guard is a memory heuristic for this 8 GB test system. It cannot identify all competing activity. Confirm available resources before starting a new series.

## CPU PNG path · 8-bit conversion

The in-memory 8-bit CPU path now quantizes directly into uint8 and clamps the multiplication result in place. One RGB int32 tensor at 3328 × 4864 would occupy 194,248,704 bytes (185.25 MiB). The input stays unmodified. The 16-bit and non-CPU branches retain their prior conversion. The compression selection and metadata pipeline are unchanged.

Use png_cast_probe.py with the two daily01 BALANCED PNGs, once without and once with --encode. CPU only, two PyTorch threads, below-normal priority, four orders AB, BA, AB, BA with the first pair discarded. A separate graphics workload was active during this CPU screen. Inputs were decoded to float32 and rearranged in memory. These are per-stage observations without disk I/O or model inference.

| Seed and memory layout | Previous cast ms | Direct ms | Previous level-1 encode with metadata ms | Direct ms |
|---|---:|---:|---:|---:|
| 70301 planar | 88.4 | 53.8 | 614.9 | 581.0 |
| 70301 packed | 85.0 | 48.5 | 552.8 | 504.5 |
| 70302 planar | 85.9 | 46.5 | 627.6 | 572.4 |
| 70302 packed | 83.0 | 47.4 | 543.3 | 515.6 |

[Cast traces](benchmarks/blackwell/results/v3_png_cast.json) and [encode traces](benchmarks/blackwell/results/v3_png_encode.json) verified byte equality for both layouts on both input images. E0 for this fixture. No extrapolation to the full workflow. Regression tests include grayscale/RGB/RGBA, fp16/bf16/fp32/fp64, non-contiguous inputs, extrema and 16-bit controls.

## Cache isolation in blackwell_pcache

The installed loader imports predictive_cache_node.py. The old closure retained tensors across sampler calls and treated any CFG batch containing branch 1 as one stream. The node now uses a per-call window released in finally. Keys track the model, patcher, weight patch revision, ordered conditioning UUIDs and branches, shape, device and dtype. Active hook schedules, controls, replaced attention or an existing model wrapper bypass reuse. A change in the model or data forces fresh evaluations. This is E3.

Existing hold inputs remain valid. Their factors now apply by position in the actual sigma schedule, with drift and cumulative bounds and at most one consecutive reuse. The new guarded option keeps the limit constant and ignores the hold factors. Selecting the previously rejected linear mode logs a warning and leaves the input model alone. Earlier measurements stay tied to their original version. The 17 cache tests pass, including an interrupted sampler, two calls on a shared wrapper and a changing LoRA revision. The real CPU server loaded the revised node with the selected extensions. The earlier GUARD_KF timings used the benchmark node before this change. No GPU performance or quality result is attributed to the new loader.

## Parallel output experiment

The isolated PNG4 profile tests one zlib stream, four separately compressed stripes, level 1 and a vertical predictor. PNG4 changes the CPU RGB8 encoder for the benchmark server only. The graph remains identical to PNG1. No edits to installed nodes are required. Gray, RGBA, 16-bit, other compression levels and unsupported devices retain the standard path. Decoder verification, comparative pixel and metadata checks run outside the timed save. The report requires one affirmative dispatch per full-sized output.

CPU-only [stage screen](benchmarks/blackwell/results/v3_png_stripes.json) with the two 3328 × 4864 BALANCED images converted back to planar float32. Four alternating passes, discard the first, two Torch threads, below-normal CPU priority, external graphics workload active. Measured through file flush, fsync and close, including metadata with non-ASCII text. E0 decoded pixels and PIL info dictionaries on these inputs. The files themselves differ.

| Seed | PyAV level 1 | 2 stripes | 4 stripes | Additional bytes with 4 |
|---|---:|---:|---:|---:|
| 70301 | 632.4 ms | 611.9 ms | 483.5 ms | 196,532 |
| 70302 | 611.4 ms | 600.3 ms | 458.7 ms | 225,131 |

The actual CPU backend and Rust client exercised two 384 × 256 parallel outputs and six standard outputs. The test checked the explicit dispatch log, original prompt, embedded workflow when present and successful decode. A future full GPU run can use paired_v2.py png01 --daily --profiles PNG1 PNG4 --seeds 70300 70301 70302 and native_report.py .blackwell-runs/v3/png01 --png-stripes. Do not count this estimate as a measured end-to-end gain.

The daily converter also recognizes the previous five PNG widgets and the six-field layout with compression before channels. Both reject ambiguous combinations. Existing measured graphs specify their saved format directly.

## C++ composition of 4× upscaler tiles

The initial CPU probe found about 300 ms of composition for six precomputed channels-last tiles, then roughly 22 ms for the final clamp. This justified a native experiment independent of RRDB convolution. The BLEND profile compiles rrdb_blend.cpp locally with clang++ in an isolated server working directory. Timed startup is recorded separately. PyTorch still runs the upscaler and its original memory management, autocast, per-tile inference and final clamp. The specialized path accepts the 1 × 3 × 1216 × 832 source, 512 tiles with 32 overlap, factor 4, three channels and CPU output only. Other configurations keep the original tiler.

The C++ routine writes into the original planar float32 output layout. It uses the same row-major addition order and postpones normalization until a pixel's last contribution. Linear ramps at the two adjoining edges always sum to 129/128. At four-way intersections the corresponding factors multiply exactly in binary. The kernel allocates neither the mask nor the 61.75 MiB full-frame divisor. Fused multiply-add contraction is disabled to preserve rounding.

[CPU timings](benchmarks/blackwell/results/v3_blend.json) use six deterministic, independently populated RGB tiles with seed 78613, two Torch threads, below-normal priority and an external graphics load. Six AB/BA pairs, discard the first. No neural inference, PCIe transfer, clamp or PNG in this timer. Native timings include any necessary rearrangement of the CPU input.

| CPU tile layout | Original median | C++ median | C++ warm range |
|---|---:|---:|---:|
| Channels last | 314.402 ms | 29.445 ms | 26.124–91.134 ms |
| NCHW | 143.744 ms | 91.015 ms | 82.790–97.036 ms |

Every comparison matched all 48,562,176 float32 values bit for bit. A second full-frame test with forced conflicting borders and corner intersections also matched, including the six progress updates. These are E0 CPU fixtures. Measure the actual layout and transfer costs before claiming a change to RRDB or the full workflow. Use paired_v2.py compose01 --daily --profiles PNG1 BLEND --seeds 70300 70301 70302 and native_report.py .blackwell-runs/v3/compose01 --blend. The report requires the C++ dispatch marker on every prompt. No binary ships with the source.

## Invariant text projections · KV64

Inspection of Anima.extra_conds showed that in inference mode ComfyUI prepares the text adapter before denoising. The new experiment targets the remaining cross-attention key and value projections in Cosmos Predict2. The live latent query and every diffusion timestep are recomputed. The sampler wrapper retains one context snapshot and up to 64 MiB total of tensor payload including the snapshot. It compares post-cast context bytes once per model call. Each attention block receives its own cached pair. The snapshot and pairs are released in finally. Hits clone the cached outputs so a later consumer cannot change them.

Only the isolated KV64 benchmark server enables the interception. It inserts one experimental node before the KSampler on top of PNG1. The experiment bypasses self-attention, training, active hooks, ControlNet, attention patches and unknown CFG or patcher identities. Changes to LoRA patch revision, context bytes, conditioning UUID order or CFG invalidate reuse. No payload survives a new sampler. The 64 MiB limit excludes transient clones, allocator overhead and model weights. The GPU overhead of comparing context bytes and copying results remains unknown.

The [CPU block check](benchmarks/blackwell/results/v3_kv_cpu.json) loaded only block 0 cross-attention weights from V5 Turbo in read-only mode. The actual Predict2 Attention implementation ran FP32 on two threads with a synthetic 512-token context and 64 query tokens. Eight different inputs matched bit for bit. Five calls reused K/V, one populated the cache and two refreshed it after a one-element context change or a simulated patch revision. Median on the five hits was 18.515 ms versus 52.389 ms in the paired control. Payload was 10 MiB. These figures measure a CPU attention block with synthetic inputs and no applied LoRAs. No speedup is attributed to the GPU. Use paired_v2.py kv01 --daily --profiles PNG1 KV64 --seeds 70300 70301 70302 followed by native_report.py .blackwell-runs/v3/kv01 --kv. The report requires positive hit counts and rejects bypasses or an exceeded payload budget.

## Per-eye correspondence and protected retries

The updated quality gate matches reference boxes to candidate boxes at most once by maximizing total overlap, using the detector scores only for filtering. It reports missing and extra boxes independently. An unmatched reference gives a worst reference IoU of zero. A scene with no reference boxes has no such score. Full-size fixed crops retain their original coordinates. No historical result was replaced.

[Region replay](benchmarks/blackwell/results/v3_regions.json) used the six non-warmup daily01 PNGs after verification against their saved SHA-256 values. The final-image CPU detector uses 0.25 for the visual diagnostic. Actual refinement counts still come from Impact sampling and decode evidence. Four HYPERSPEED eyes matched one to one, with IoU from 0.967 to 0.978. On 70301 the two fixed eye SSIM values were 0.641 and 0.682. On 70302 they were 0.699 and 0.629. The lowest relative Laplacian variance was 0.826 on 70301. Similar boxes do not guarantee unchanged highlights, iris contours or texture.

The earlier corrected V2 snapshots measure a different point, before each Detailer at its 0.40 threshold. Among ten seeds, tcKF lost one of eight reference faces, seed 441. The 0.20/0.25 variant matched all eight. Both matched all 18 reference eyes. The precomputed records use rounded top-three scores. A separate [CPU replay through the installed Impact Subpack](benchmarks/blackwell/results/v3_monitor.json) checked the actual wrapper on 18 detector calls, three seeds, three variants and two stages. Seed 441 produced face confidence 0.45289 in the reference, no accepted face with tcKF and 0.45498 with tc20_25. Seed 442 had a strong face and both eyes. Seed 448 had no accepted face and one eye in every version. No new sampling took place during either replay.

### Explicit front-facing portrait experiment

Use paired_v2.py portrait01 --daily --profiles PROTECTED --seeds 70300 70301 70302 and analyze with protected_pair.py .blackwell-runs/v3/portrait01/PROTECTED. This experiment expects one face and two eyes for the specific synthetic portrait. It records unmodified accepted SEG boxes, confidences and each stage’s actual crop count. Missing or extra regions, unfinished crops or a margin at or below 0.055 trigger one attempt with both TeaCache nodes removed. This experimental band comes from the 0.054 score change observed on 441 plus rounding uncertainty. It is uncalibrated. No threshold changes. Both attempts retain the seed, steps, detectors, LoRAs, upscale and PNG settings.

A fallback selects the unaccelerated sampling attempt and keeps both PNGs. A remaining risk is flagged for review. Unique cases like 448 can waste a retry and are not evidence of a missed refinement. No retry is attempted after a failed prompt, server failure or missing evidence. The ordinary timing report excludes this profile. The dedicated report includes the sum of prompt times and cumulative wall time through download and verification, including the first attempt. A simulated server test verified both paths, the retry cap, accounting and rejection of incomplete logs. Real GPU validation remains open.

## Checkpoint · SAM image reuse · 2026-12-13

Experiment 1f23071b4 uses the installed Impact Pack, SAM ViT-B and eye detector on the corrected run4 pre-eye outputs. It reuses only the encoding of byte-identical RGB pixels inside prepare_device / release_device. Each box still gets a prompt decoder call. The first interrupted attempt left no recoverable result. A bounded CPU replay completed with two threads and a local log in .blackwell-runs/v3/sam-pause01.log.

| Seed | Category | Eyes | Encoder calls original → shared | Mask pixels | Nonzero | Combined mask |
|---|---|---:|---:|---:|---:|---|
| 415 | Cold warmup | 2 | 2 → 1 | 1,011,712 | 51,992 | torch.equal |
| 421 | Warm | 1 | 1 → 1 | 1,011,712 | 68,451 | torch.equal |

Forward hooks counted calls. Original/shared times for make_sam_mask were 16.797/8.050 s cold and 7.850/7.818 s warm in reversed order. No warm two-eye pair was measured. The inputs were decoded 8-bit PNGs. The checks covered combined masks only. Individual masks, full-precision live inputs, sampling, output fidelity, VRAM, latency and GPU reuse remain unverified. Three targeted tests passed for reuse, invalidation, unsupported inputs, interruption cleanup and model changes.

The prior GPU evidence remains daily01, detail01 and native01. HYPERSPEED stays E3 due to iris changes. Native02 was interrupted before a completed image. BLEND, PNG4, KV64, PROTECTED and TRT_STREAM lack full workflow GPU validation. The 28.92 s user observation included a single eye. No new GPU run or performance claim accompanies this pause.

## V4 follow-up · 2026-12-13

The SAM pause was superseded. See [the community audit and new GPU evidence](COMMUNITY-OPTIMIZATION-RESEARCH.md). Fresh PNG1, BLEND, PNG4, KV64, SAM1, two forecast modes, two DCT scales, individual K caches, VAE2D and one W8A8 projection were exercised at full resolution. No new stable profile or default. The historical medians and the one-eye observation above remain separate.
