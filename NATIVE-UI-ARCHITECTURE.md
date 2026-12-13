# Blackwell Native UI architecture

## Boundary

The local Python executor and its installed frontend 1.61.17 remain authoritative. The Rust client is an independent program. No package is installed in ComfyUI and no frontend bundle is replaced. The renderer uses eframe 0.31.1 and wgpu 24.0.5 with winit via eframe. The optional compatibility application uses Wry and Tao on Windows. WebView2 loads the server's original frontend. Any workflow requiring custom JavaScript should still open in the original frontend.

## Data flow

1. Load UI JSON, API JSON or PNG text chunks into separate Serde values. Preserve ordering, links, existing IDs and unknown extension data. Layout is a projection. For UI documents, a position edit changes only the corresponding position. API layout is ephemeral. Export uses create-new and sync. A PNG stays untouched.
2. Walk actual consumer ports to display reachable CLIP text encoders. Never assign text by ID. The UI-to-API adapter maps a bounded list of standard widgets, checks required inputs and source slots against the live catalog, and resolves both legacy and object links through reroutes. Other workflows retain the original UI fallback. With both records, the embedded prompt is the executable graph. The client checks resolvable CLIP roles across both records. It does not execute JavaScript widgets or validate every possible discrepancy.
3. Connect to 127.0.0.1 on a numeric port. The HTTP client disables redirects and proxies. Fetch /object_info and a bounded history. Each job carries a fresh UUID and client ID, with cancellation scoped to that job. Use /history/{id} to reconcile terminal state after a disconnect. No automatic resubmission. A crash that loses backend history still requires explicit recovery.
4. Tokio services HTTP and WebSocket outside egui. Control events travel through a bounded channel of 64 entries. Progress and binary previews use independent latest-value slots. Type 1 carries a format header. Type 4 has a length-prefixed JSON header. Ignore unrelated job IDs. Decode on a blocking worker, limit decoded dimensions and bytes, display a 640 px preview or a 1280 px result thumbnail. Decode previews at most eight times per second. Share the binary payload and decoded preview with the renderer. Reuse one texture and allow manual release. Progress schedules an update after 50 ms while completion and errors request an immediate redraw. Full images and metadata live on the server.
5. Render on input and network updates. The canvas rejects invisible rectangles and reduces detail at low zoom. Hit testing is linear. A spatial index is justified only after profiling large graphs. The benchmark loop forces repaint for 200 frames, separately from normal operation.

## Compatibility and trust

The optional shell restricts top-level navigation to the exact loopback origin, denies popups and adds no scripting bridge, file API, injected JavaScript or shell command. Keep the server's CSP. The original backend still determines which installed extensions it serves. A navigation restriction does not isolate resources loaded by a page. Extension parity, permissions and WebView2 profile isolation require dedicated validation before distribution.

[Tauri 2](https://v2.tauri.app/) provides a [capability system](https://v2.tauri.app/security/capabilities/). The initial experiment needs no IPC commands. [Wry](https://github.com/tauri-apps/wry) keeps this shell narrow. Compare Iced and Slint only if profiling identifies a specific layout, memory or accessibility limitation. No measured cross-framework ranking exists.

## Licensing and attribution

This work is in the GPL repository. The [official frontend](https://github.com/Comfy-Org/ComfyUI_frontend) is GPL-3.0. No frontend sources, assets or proprietary Anima Booster implementation are copied. [egui/eframe](https://github.com/emilk/egui), [wgpu](https://github.com/gfx-rs/wgpu), [Wry](https://github.com/tauri-apps/wry) and [Tauri](https://github.com/tauri-apps/tauri) offer MIT or Apache-2.0 terms. [Tao](https://github.com/tauri-apps/tao) uses Apache-2.0. Keep Cargo.lock and audit full dependency and font notices, WebView2 redistribution and third-party extension terms before packaging any binaries.

## Potential native execution

Keep queueing, prompt validation, model residency, dynamic weights, LoRAs, tokenization, schedulers and noise in Python while testing individual native kernels with measured inputs. First candidates are shape-bounded RRDB and repeated crop operations. A C++/CUDA operator should share the current CUDA stream, allocator and failure policy and retain a PyTorch reference. Validate changing shapes, offload, patch identity and peak device memory before registration. A later Rust executor would need safetensors validation, memory accounting, explicit sampler state, VAE and custom-node interoperability. Require matching seeded crops, metadata and saved outputs before migrating a stage. There is no dependency on a native inference rewrite.

## Optional base-image engine

The default Engine::Comfy submits the original graph. The separate NativeBase action in src/engine.rs supports the [sd-server API at 786ac39b](https://github.com/leejet/stable-diffusion.cpp/tree/786ac39b36526c7d1b880b4f5bb316d278dc7b75) (MIT). No external server code is linked. Start the app with `--sd-port 1234` to expose the optional action. For an explicit headless comparison use `blackwell-native.exe --sd-port 1234 --probe --enqueue --workflow synthetic-api.json --sd-output new-base.png`. The external engine must be configured separately. No shell, downloads, remote hosts, redirects, system proxies or JavaScript bridge are used.

The request walks the KSampler edges to the model, text encoders, latent and VAE. It restricts geometry, checkpoint name, scheduler, LoRA paths, text and seed range. It checks GET /sdapi/v1/options before POST /sdapi/v1/txt2img. The bounded response is decoded off the UI thread and the returned 832 × 1216 PNG bytes are saved to a new file. The operation has no implicit retry. A checkpoint stem cannot attest the model weights or encoder, VAE, LoRA order or seed semantics at the server. Euler ancestral maps to euler_a with discrete scheduling as an experiment. The server may reorder LoRAs. The transport test covers the request and response only. Keep ComfyUI for exact graph execution and custom nodes.
