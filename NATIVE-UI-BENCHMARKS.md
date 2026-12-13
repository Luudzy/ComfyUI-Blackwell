# Native UI measurements

## Windows development build · 2026-12-13

Rust 1.99.0, eframe 0.31.1 and wgpu 24.0.5. Start in native-ui and run bench.ps1 after building. The corrected camera path keeps nodes in view throughout. The first attempt allowed the 10-node graph to pan completely away, so it is excluded. The following series used the corrected path before the later compact-label and workflow-navigation changes. [Raw counters](native-ui/benchmarks/pan01.jsonl).

| Nodes | Minimum visible | Private bytes MiB | Working set MiB | CPU ms | Frame intervals p50 / p95 / p99 ms | App update p50 / p95 / p99 ms |
|---|---:|---:|---:|---:|---|---|
| 10 | 3 | 366.2 | 293.3 | 1375 | 2.296 / 21.244 / 21.481 | 0.520 / 0.845 / 0.936 |
| 50 | 6 | 368.5 | 294.3 | 1375 | 2.593 / 21.172 / 21.568 | 0.549 / 0.950 / 1.193 |
| 100 | 15 | 366.3 | 294.2 | 1469 | 2.573 / 21.239 / 21.504 | 0.631 / 0.963 / 1.076 |
| 500 | 18 | 368.1 | 296.1 | 1531 | 2.641 / 21.245 / 21.569 | 0.692 / 1.142 / 1.307 |
| 1000 | 18 | 369.8 | 297.2 | 1484 | 3.456 / 12.041 / 12.455 | 0.752 / 1.181 / 1.317 |

One process per size, 200 forced frames and four discarded for quantiles. Memory is sampled peak for the renderer process, CPU is sampled cumulative process time including startup. These are callback intervals and CPU update time in an automated pan. Neither GPU completion, presentation latency nor human input latency was measured. A hidden-window launch can affect scheduling. A second test opened a complete V5 PNG with 18 nodes. Screenshot capture overhead makes smoke timings unsuitable for ranking.

## Local integration

The isolated CPU server used ComfyUI 0.48.0, frontend 1.61.17 and no intermediate execution cache. A first cached attempt correctly returned history but reused the prior file. The fixture now explicitly requires two fresh files. The default catalog had 710 types and the custom allowlist had 929. Both CPU tests submitted EmptyImage → SaveImage, verified history, received status over WebSocket, displayed result dimensions, reimported the saved PNG and validated both prompt records and decoded dimensions (384 × 256). The deferred V5 integration must separately show actual sampler and Detailer execution.

## Comparison protocol

The first native / WebView2 / Brave session ended early. The second native sample had no process, WebView2 reported a completed local document and exited early, and Brave was never measured. Reject the series. The updated script requests minimized windows and rejects missing or decreasing CPU counters. Run probe_backend.py with the backend path and --idle to obtain process-tree samples against a single isolated CPU server. Check that each window has loaded the same default document. Different user interface states or backends invalidate comparison. No resource advantage has been demonstrated.

Repeat with the same preview settings and one active window, then measure interaction, real generation, event throughput, dedicated and shared GPU memory, idle CPU, private working set, errors and sustained growth. A GPU run must not overlap a game or a heavy compilation.

### Additional checks

The Rust suite also tested the repository default workflow with ten nodes and ten links. A dual-record PNG fixture checked that unknown metadata within the workflow survives, and that reversed CLIP roles in the API prompt prevent submission. The loopback fault injector separately verified error delivery, reconnect without duplicate POST, preview/result separation and targeted cancellation. It reports behavior, without latency or throughput claims.

## UI conversion integration

The expanded CPU fixture converted the backend default_workflow.json to ten API nodes using the live 929-entry catalog. This was a dry run with no model execution. Four independent submissions then completed. The first two used the API and its embedded PNG prompt. The next two used a synthetic UI graph with an intervening reroute, then the PNG carrying both graph records. A fresh file was required each time. Prompt equality and dimensions were checked on all four, and the last two preserved the complete workflow including the extension test field. All eight Rust tests passed. The new tests cover named conditioning ports, widget controls and exclusion of cyclic or incompatible link choices.

### Cross-branch CPU verification

Use the backend venv to run `probe_backend.py <backend> --extensions --cancellation --parallel-png` with an optional repeated `--fixture <benchmark-graph.json>`. The parallel option requires the engine branch's experimental nodes. A fresh CPU-only server returned no extension import errors. An independently prepared 18-node BALANCED and 20-node HYPERSPEED API graph from daily01 were each converted to a synthetic UI fixture with reversed node order. The Rust export matched each input graph exactly, including both LoRAs, shared conditioning, both detectors, the two Detailers and the cache links. This exercises a known widget serialization, without loading weights or running the V5 model. It cannot certify frontend-originated extension state.

Eight live 384 × 256 outputs passed. Two used a direct API graph and its PNG replay, two used a rerouted UI graph and its replay. Four used SaveImageAdvanced with the old and new PNG layouts and the corresponding replays. The live probe required two positive confirmations from the parallel encoder and checked embedded JSON after every save. Running and queued cancellation passed separately on that server.

## Transport and RGB decode · 2026-12-13

The live CPU server used --cache-none with synthetic EmptyImage and SaveImage. Four independent runs each opened a fresh server and one Rust debug process. Every process requested 64 distinct new jobs over the same session. Timings begin before building each request and end on receipt of the decoded 1024 × 768 result. The test verified all 256 PNG checksums and embedded API graphs, required unique IDs matching each completion in order, and sampled client memory about every 50 ms. This includes local CPU generation, transfer and decode. There is no window or renderer in this probe.

The order was RGBA, RGB, RGB, RGBA. Both variants used the same transport. In the first path the decoded RGB result was expanded to RGBA before conversion to egui. The second constructed egui pixels directly from RGB. The reference executable was built immediately before the RGB change. Each process discarded the first result from latency percentiles. NT private bytes, unique resident bytes (USS) and resident set (RSS) are sampled client maxima. CPU seconds sum the final samples of the two client processes per variant. They can miss work between the last sample and process exit.

| Decoder | Warm jobs | p50 ms | p95 ms | p99 ms | CPU seconds | Private MiB | USS MiB | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RGBA conversion | 126 | 86.241 | 96.372 | 107.065 | 9.00 | 10.62 | 9.09 | 23.38 |
| Direct RGB | 126 | 68.043 | 79.402 | 97.250 | 6.64 | 9.96 | 8.59 | 22.01 |

[Raw samples](native-ui/benchmarks/soak01.json). Use the backend venv with OMP_NUM_THREADS and MKL_NUM_THREADS set to 2, then run `probe_backend.py <backend> --soak` from native-ui. An external graphics workload was active. These short runs cannot demonstrate long-term stability, renderer efficiency, GPU generation performance or superiority to other frontends. The image tests compare exact display pixels to the previous path for RGB, RGBA and grayscale with and without downsampling. A simulated burst of 500 progress notifications and 501 preview images delivered the latest differently sized preview, then the actual result and one completion.

## Editing test · 2026-12-13

17 Rust tests passed with the compatibility feature, including paired undo/redo, exact u64 and invalid value rejection. With ComfyUI on CPU, the 8-job loop changed a color in one visual graph and two reloaded PNGs. Each result preserved the expected workflow, extension payload, API graph, reroute and actual pixel color. Both 18/20-node synthetic V5 fixtures exported the expected graph after a CFG change and seed 9223372036854775825. No model was loaded for those two checks. Pending and running cancellation, disconnect, burst and error probes passed. These checks use the shared edit implementation without simulating pointer input.

## Release probe · 2026-12-13

From native-ui use `cargo build --release --locked --features compat -j 3` and the corresponding test command. The release artifacts measured 12,954,624 bytes for blackwell-native.exe and 862,208 bytes for blackwell-compat.exe. These are file sizes. No RAM or rendering speed inference follows from them.

* GPU integration used `probe_anima.py <blackwell-dev-root> rust_v4_01` with paired_v2 from 96630f373 or later, under the development GPU guard and ownership check. Use a fresh run name to reproduce. It requires the corrected synthetic fixture, post01 PNG1 controls and original models in read-only use. One isolated loopback ComfyUI 0.48.0 server on 8190, current Kitchen, DynamicVRAM, two benchmark LoRAs, 20/16/10, saved 3328 × 4864 PNG. Two separate invocations of the release Rust CLI, one resident server.
* Seed 70300 took 37.768 s cold and 70301 took 31.326 s warm from spawning to exiting the client. Peak sampled GPU memory was 7568 MiB including server and desktop. This measures a headless integration, with one warm observation. It cannot rank clients. Both jobs returned success, a final viewing thumbnail of 876 × 1280 and matching history. The server wrote full images. Graph metadata, source preservation and one face plus two eye refinements were verified. Both PNG SHA-256 values matched the equivalent Python client files. The two runs cover 97,124,352 RGB channels.
* Local evidence lives under the engine's .blackwell-runs/v3/rust_v4_01/PNG1. The adapter for stable-diffusion.cpp was tested separately using probe_sd.py and an HTTP fixture. One exact synthetic PNG with metadata and eight expected rejections per build. No weights were loaded by this adapter.

The CPU-only release regression against the actual backend catalog found no extension import failures. Both synthetic conversions preserved the 18 and 20 node graphs with reversed node order and synchronized CFG and unsigned seed edits above 2^63. Live cancellation worked for running and pending jobs while preserving an unrelated running job. Eight test PNGs passed pixel and metadata checks, including two parallel encodes. These tests do not operate an actual browser.
