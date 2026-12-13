# Blackwell Native UI · experimental

## V4 · 13 December 2026

Resumed after the earlier pause. Client 6d6e94b2c, GPU integration probe e60310e84. Built both Windows releases with the compat feature. Debug and release each passed the same 17 Rust tests and the synthetic sd.cpp transport contract. Clippy passed with warnings denied. The real release client submitted two complete 20/16/10 synthetic Anima API jobs to ComfyUI on SM120. Both full PNGs matched the respective Python client files by SHA-256. See NATIVE-UI-BENCHMARKS.md for the exact scope.

Next validate the real 1.61.17 frontend export and re-import, then measure Brave, WebView2 and the native window with equal preview settings. The separate sd.cpp base action is still a protocol prototype. Test it with a pinned local sd-server and a verified model set before drawing conclusions about generation. Retain the regular Run action and JavaScript fallback.


## Pause checkpoint · 2026-12-13 09:00 BRT

The goal is paused. Resume from d699296db on experimental/native-ui-rust. The debug native and compatibility executables were built with the locked dependencies. The synchronized editor passed 17 Rust tests, Clippy, both synthetic V5 conversions and eight CPU PNG submissions. The two V5 fixtures preserved all unedited inputs with CFG 4.125 and seed 9223372036854775825. The probe checked rendered pixels and embedded workflow and prompt data. It did not execute Anima. See NATIVE-UI-BENCHMARKS.md for scope.

### P0 when resumed

1. From native-ui build both executables with `cargo build --release --locked --features compat -j 1`. Run the release tests. Keep this separate from controlled GPU timings.
2. Use the Rust client with the full synthetic Anima workflow, including both refinements and final 3328 × 4864 PNG. Verify actual history, saved metadata, region counts and pixels. Test frontend 1.61.17 → Rust → frontend and compare the submitted graph with the original.
3. Extend unsupported widgets, wiring and visual fidelity. Preserve the original frontend and its JavaScript extensions via fallback. No privileged extension bridge.
4. Compare Brave, WebView2 and native at matched DPI, preview policy, workflow and backend. Record private and tree RAM, CPU, VRAM, responsiveness, latency percentiles and generation impact. The earlier WebView2 attempt was incomplete. The 256 headless CPU outputs cannot establish window performance.
5. Verify and extend on-demand painting, culling, bounded textures and preview backpressure under load. Preserve terminal events and finals. Evaluate local backend ownership and profile controls. Track remaining gaps in NATIVE-UI-COMPATIBILITY.md.


Branch experimental/native-ui-rust. The Python installation and original frontend are unchanged. The native executable is a working client under development. The optional compatibility executable hosts the original frontend in WebView2.

## Build and run on Windows

From native-ui with the installed MSVC Rust toolchain, use a running local backend. The default port is 8188. Substitute its actual port. Opening a document never queues it. Run submits an API graph. With no document the app starts with a small EmptyImage example.

```powershell
cargo build --locked --features compat
cargo test --locked --features compat
.\target\debug\blackwell-native.exe --port 8188
.\target\debug\blackwell-compat.exe --port 8188
```

Use Open or drop JSON or PNG onto the canvas. Click nodes in the sidebar or canvas. Shift toggles multi-selection. Drag empty space to pan, use the wheel to zoom and F to fit. Edit API scalar inputs or select a compatible source for an existing API link in the inspector. On a supported UI-only graph, connect to the server to convert against its catalog. The widget adapter supports the ten types in the bundled default graph and a few additional standard nodes. Unrecognized layouts, custom widgets, bypass modes and non-fixed seed control stay in the original UI. Ctrl+O opens, Ctrl+S exports a new file, Ctrl+Z and Ctrl+Y traverse edits, Ctrl+Enter submits. Copy-only export protects the original document. The original UI link opens the local server in the browser. Open the corresponding workflow there for unsupported features.

## Verification

```powershell
.\target\debug\blackwell-native.exe --port 8188 --probe
.\target\debug\blackwell-native.exe --port 8188 --probe --workflow .\synthetic-api.json --enqueue
& $BackendPython .\probe_backend.py $BackendRepo --extensions
.\bench.ps1
```

The enqueue example requires an explicit API fixture. The integration script creates its own. Define BackendPython as the venv Python path and BackendRepo as the ComfyUI checkout path. Use a current Windows PowerShell 7 shell for the measurement helpers. Do not run benchmark helpers during controlled generation.

Eight Rust tests passed. Verified real CPU backend queue, history, completed image, PNG replay and node discovery. The actual default graph passed semantic JSON export and import. Embedded API and UI graphs with contradictory encoder IDs are rejected before submission when both paths are resolved. Native graph editing is partial. Real extension widgets, V5 generation from Rust, job cancellation under load, reconnect and original frontend round trips remain open. See [compatibility](NATIVE-UI-COMPATIBILITY.md), [architecture](NATIVE-UI-ARCHITECTURE.md), [measurements](NATIVE-UI-BENCHMARKS.md) and [next milestones](NATIVE-UI-ROADMAP.md).

### Transport fault injection

Run probe_events.py in native-ui with the backend venv after building the debug executable. Three scenarios passed on a loopback fixture. A 500-event progress burst followed by a preview, disconnection and reconnection produced a final result with one submission. Cancellation addressed only the newly submitted ID. An execution error after another progress burst reached the client. This test uses simulated protocol endpoints. Real V5 cancellation and recovery still need integration tests.

### Live cancellation

Run `probe_backend.py <backend-path> --cancellation` from native-ui. A temporary CPU-only delay node accepts interruption. The client cancelled its running job, then removed its pending job while an unrelated running prompt completed successfully. Queue, history and four subsequent 384×256 PNG outputs verified normal recovery. This does not test kernel interruption during CUDA work.

### Benchmark graph conversion and Save Image Advanced

Use `blackwell-native --port 8188 --probe --workflow input.json --export-api new.json` for a local catalog-backed export. This command does not queue a job and refuses an existing output path. The CLI rejects combining export with enqueue. In addition to the standard nodes, the converter accepts the tested Anima Booster loader, AnimaTeaCache, SAMLoader, UltralyticsDetectorProvider, fixed FaceDetailer and two SaveImageAdvanced PNG layouts. A non-empty wildcard or changing seed still requires the original UI. The cache node's two widget layouts are recognized but have no live generation test. Results are recorded in NATIVE-UI-BENCHMARKS.md.

### Conditioning validation

Ten Rust tests passed. Both API export and submission check the actual output index for paired conditioning through reroutes. One fixture swaps outputs without changing encoder IDs. Another changes static CLIP text in a dual record. The client rejects both. Linked text, wildcard expansion and dynamic prompts cannot be certified by comparing literal text. The full eight-output CPU probe, both cancellation checks and the reconnect, cancel and error protocol tests passed after this change.

### Client soak and preview policy

Eleven tests passed along with Clippy, four transport fault/burst cases and 256 CPU saves in the client comparison. Use `probe_backend.py <backend> --soak` to repeat 64 synthetic jobs with a single debug client. The CLI flag --repeat explicitly submits multiple jobs and is restricted to the enqueue probe. Live preview decoding starts at most eight times per second. The final image uses an independent path. These measurements exclude the wgpu window. No comparison to the browser or WebView2 is implied.

### Step selection

Open an API graph or a supported fixed-seed workflow. When the inspector identifies one KSampler, its VAEDecode, a FaceDetailer using face_yolov8m.pt and a second FaceDetailer using eye_yolov8s.pt in this order, it offers Reference 30/24/16 and Daily E3 20/16/10. Each click edits the three step counts together. Undo restores the previous counts. Saving a copy or exporting an API document still requires a new filename. Changing steps does not select the QUALITY or BALANCED runtime, change a seed, alter detector thresholds or enable caching.

The resolver uses the image and detector links and returns no preset for unsupported or ambiguous chains. Mixed UI and API documents must have matching steps and known fixed widget layouts. The two synthetic V5 probes confirmed detection. Fourteen Rust tests passed, including group reversal and synchronization of the UI and API representations. Visual button testing and a full V5 run from this client remain open.

## Synchronized widget edits · 2026-12-13

Open a supported UI JSON or PNG and select a node. The inspector now updates the frontend widget and its scalar API input together. A single undo restores both. Original UI marks fields without a safe binding. Full-width integer seeds use decimal text. Lists, ranges and types follow the local node catalog. A format switch in Save Image Advanced still requires the original UI.

For a dry run against the local catalog use a new destination and replace the example ID with the desired KSampler. The file passed to --workflow stays unchanged.

```powershell
.\target\debug\blackwell-native.exe --probe --port 8188 --workflow input.json --set-input 7 steps 20 --export-api edited-copy.json
```

Each --set-input takes an ID, an input name and a JSON literal. --enqueue submits to the server only when explicitly requested.
