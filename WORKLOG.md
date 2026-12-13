# Work log

## 2026-12-10

- Queried the Ludy vault, checked existing model files and indexed the new
  project's notes after writing them.
- Cloned official upstream, marked its commit and created a baseline worktree.
  Fork installation and output live on D:. Source models are referenced on F:.
- Added repeatable API workflow execution, CUDA Events, Windows DXGI memory
  measurements, NVML telemetry and pixel comparison.
- Profiled offered models on the RTX 5060 and validated exact RoPE reuse.
  It shipped as commit 7d7d81249.
- Paired Anima block prefetch comparisons included 768², 1024² and LoRA.
  The candidate produced equal decoded pixels. Experiment commit 04b65bf30
  retains the gated code following the repeat and PCIe analysis.
- Measured PCIe copy rates, VAE encode/decode, BF16 GEMM, SDPA and a native
  SM120 launch. The ER-SDE transfer experiment did not deliver a measurable
  warm-runtime improvement. Saved raw traces, reports and experiment branches.
## 2026-12-12

- Resumed the revised handoff and recovered the Obsidian decision history. Read model headers without loading tensors.
- Rendered the seed 415 reference and cache variant sequentially. Compared this pair with the four completed pairs and reviewed eye colour in the existing outputs.
- Measured lossless PyAV PNG compression on five saved images and added an optional PNG compression setting for validation.
- Ran the two TeaCache threshold variants, the five-seed alternating holdout, the eye-refinement probes, and the KSampler-only pilot sequentially. Reviewed face and eye crops and kept the cache recipes experimental.
- Verified PNG pixels and metadata on four API pairs. Added a regression test for the legacy omitted control. The focused suite passed 13 tests.
- Measured the 4x-AnimeSharp autocast scopes with equal output and equivalent time and memory. Recorded the next predictive-cache experiment and retained the raw measurements locally.

### V2 recovery

- Verified all 64 historical submissions including warmups in run2/run4 and 192 PNG artifacts. Preserved the incomplete run5 and both sensitivity datasets.
- Traced the UI graph through reroutes, paired outputs and conditioning branches. Eleven regression tests passed. Converted a read-only UI source and rechecked its hash. The current eye denoise differs from the historical reference (0.31 vs 0.45). Keep the benchmark at 0.45 for all profiles.

### Windows ownership and V2 pilot

- Verified a redirected Python parent had exited during a live GPU job. Bound the lock to its actual runner. A concurrent acquisition was refused. The project Stop hook returned continue=false. No active Claude benchmark was detected. The separate CLI Goal billing state remains unverified.
- The V2 pilot uses isolated 127.0.0.1 servers and scratch user, input, temp and output folders. A 21.41 s client sampling gap affected the first BALANCED measurement. Preserve the row and exclude its paired timings.
- Added sampler-scoped, drift-limited reuse for independent K, Face and Eye experiments. No model-owned tensors. Nine cache tests and 58 combined tests passed. The paired report now compares the correct list of stages.

### V2 interrupted sessions

- pilot01 before the unexpected reboot and pilot02 before the requested restart are preserved under .blackwell-runs/v2. Revalidated all completed images, including the second Portable warmup and Portable 60202. No measured Portable 60201 completed in pilot02. No 60202 completed in pilot01 for Portable.
- Published experimental commits through 7db4324ce to blackwell-dev only. A full check_publish.py pass preceded the push. Main confirmed at 26f92c374. The pending TensorRT trunk test uses the existing GPU lease, bounded dynamic tile sizes, 4x-AnimeSharp and two complete 3328x4864 tensors.

### V3 initial daily screen

- Recovered the completed TensorRT trunk results and verified the numbers against the local file.
- Ran three isolated servers, one warmup and two measured seeds per profile. All nine PNGs and all 27 refined regions verified. Recorded client, server and file milestones. The two candidate caches change iris details. No promotion.
- Attached exclusive synchronized stage timing to the optional profiler. Instrumented runs are excluded from paired speed summaries.

### V3 integrated native pilot

Validated 12 complete native01 rows against server logs, metadata, CRC and decode. PNG level 1 reproduced all 97,124,352 measured RGB values across the two seeds. The first integrated TRT path was slower at the upscale node. See HYPERSPEED-V3-REPORT.md. The diagnostic profiler separates nested calls and unassigned cost. Focused Python suite passed 64 tests.

### V3 readiness

- Isolated native02 was stopped during the first TensorRT build. No image produced. Windows dedicated memory telemetry checks before and during each paired run now reject another large process.
- Added a counterbalanced study planner and replay analyzer. No direct reference versus daily comparison has run yet.
- Removed CPU int32 staging in PNG 8-bit output. Encoded bytes exactly matched the previous path in four full-resolution fixtures. 90 focused Python tests passed.
- Native UI work is isolated in its own worktree. Rust build, Clippy, five unit tests, two CPU backend round trips and three fault scenarios passed. The first resource comparison ended early. No claims of UI parity.

### 2026-12-13 · Cache isolation and parallel PNG

- Scoped blackwell_pcache per sampler, disabled rejected extrapolation with an explicit warning and tested patch changes and interrupted runs.
- Validated old and new SaveImageAdvanced PNG layouts. Four stripes saved 149 and 153 ms per CPU file on two fixtures including flush and sync. PNG4 remains a benchmark option.
- 125 focused Python tests passed. Real CPU ComfyUI plus Rust exercised eight jobs, two cancellations and both 18/20-node benchmark graph reconstructions. No concurrent GPU benchmark.

### 2026-12-13 · Native 4× composition

Built and checked a C++ CPU path for the six-tile fixture. The median on precomputed channels-last tiles fell from 314 to 29 ms with substantial variance and a competing graphics load. NCHW fell from 144 to 91 ms. No end-to-end claim. 131 tests passed with BLACKWELL_TEST_BLEND=1.

### 2026-12-13 · Anima invariant projection probe

The first V5 cross-attention block passed an eight-input CPU comparison including context replacement. KV64 is restricted to an isolated runner. The native-enabled suite passed 142 tests. The real GPU comparison remains queued behind the reference study.

### 2026-12-13 · Regional diagnostics

Replayed corrected pre-detailer scores and six final images. Confirmed the installed detector returns one-element confidence arrays and validated the observer on 18 CPU calls. Added a single guarded retry with billing and explicit review. The Rust client verified synchronized preset changes, burst handling and direct RGB conversion. Its separate CPU-only 256-output screen measured p50 68.043 ms versus 86.241 ms with the older conversion.

### 2026-12-13 · Pause

Preserved the synchronized Native UI editor and the SAM experiment. Three SAM isolation tests passed. CPU replay 415 and 421 compared final masks exactly. Only the cold case had two eyes. See HYPERSPEED-V3-REPORT.md for limits and DEVELOPMENT-CHECKPOINT.md for the P0 order.

### V4 · isolated study

Implemented per-box SAM validation, an opt-in eye-only patch, raw and pre-head Chebyshev forecasts, DCT scale transitions and a single-frame WanVAE probe. The earlier SAM pause is historical. Separate profiles preserve the PNG1 control and never combine predictors. The first projection trace exposed reversed Kitchen W4A8 codebook and correction arguments in the probe. Keep proj01 as evidence and measure only the failed W4A8 cases again.

### V4 · verification

Real sessions used sequential guarded servers on SM120. The isolated TensorRT independent-stream trial completed with six tiles per job and no fallback. The postprocessor saved 0.924 s median after warmup, with a 104.639 s build. A controlled 30/24/16 versus 20/16/10 screen and separate 16/12/8 session completed. No early release or profile change. See COMMUNITY-OPTIMIZATION-RESEARCH.md for the results and exclusions.

Python regression passed 171 tests with the C++ path enabled. Native UI e86f22939 passed Clippy and 17 tests in each build, the mock contract, the CPU backend probe and two real full PNG submissions via release Rust. Source, graph fixtures, logs and evaluation panels remain local as appropriate.
