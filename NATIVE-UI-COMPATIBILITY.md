# Native compatibility matrix

Reference environment uses ComfyUI 0.48.0 and frontend 1.61.17. Implemented means a specific behavior was exercised. Partial includes code paths without a full integration test. Original UI fallback opens the existing frontend and may require reopening the workflow.

| Feature | Status | Scope |
|---|---|---|
| API graph submission, local queue count, history, final image | Implemented | CPU fixture, eight unique jobs and eight verified PNGs |
| API and embedded PNG prompt import | Implemented | PNG replay through the Python executor and real V5 PNG opening |
| Unknown JSON fields, IDs, widgets, link forms | Partial | Copy-only export, fixture equality and nested structures preserved. Real frontend round trip outstanding |
| Conditioning | Partial | Paired ControlNetApplyAdvanced and InpaintModelConditioning output slots checked. Static CLIP widget text checked against the prompt where available. Custom dynamic text semantics still need original UI |
| UI-only workflow execution | Partial | Converted the bundled ten-node graph against the real catalog. Six UI and embedded PNG submissions passed, including both SaveImageAdvanced PNG widget layouts |
| API link changes | Partial | Inspector offers existing typed outputs, rejects downstream cycles and list outputs, records undo. New nodes and freehand wiring remain pending |
| Pan, zoom, selection, drag, scalar widgets, undo, redo, shortcuts, file drop | Partial | Undo and redo for layout, API and supported UI/PNG scalar edits. Unknown widget layouts, linked inputs, changing seeds and active wildcards require the original UI |
| Search and dynamic node schema | Partial | /object_info catalog and input metadata. No arbitrary JS widgets |
| Groups, subgraphs, reroutes, notes, model and extension management, mask editor | Compatible via fallback | Preserve serialized properties in native mode |
| Queue cancellation, reconnect, error recovery | Partial | Targeted job ID and history lookup. Real CPU server verified pending and running cancellation, unrelated job preserved. Disconnection verified on a protocol fixture only |
| Live preview and memory pressure | Partial | Binary types 1 and 4, latest value, eight decodes per second, minimized preview suppression and manual texture release. Automatic VRAM policy pending |
| Anima Booster, Impact Pack, Impact Subpack, FaceDetailer, EyeDetailer | Partial | Fixed seed and empty wildcard only. Dry-run benchmark graphs reproduced both FaceDetailer instances with separate detectors. Original UI for extension behavior |
| SaveImageAdvanced, AnimaTeaCache, blackwell_pcache, blackwell_sage3_exp, LoRA and upscale nodes | Partial | API passthrough, native editing and execution require node-specific checks |
| JS extension execution inside egui | Incompatible | No JS runtime or privileged plugin bridge |
| Tabbed documents, freehand link creation, minimap, gallery of results, animation parity | Pending | History currently shows one result per entry |
| Soak, accessibility, DPI and multi-monitor parity | Partial | Four short CPU client series of 64 jobs. No long-running window test. AccessKit enabled, accessibility unverified |

## Local custom node inventory

Static names only. Anima Booster has one frontend JS file with node registration and drawing hooks. Impact Pack has 15 JS files including widgets, graph loading, connection and execution hooks, event subscriptions and HTTP requests. No JS files were found under the installed Impact Subpack, blackwell_pcache or blackwell_sage3_exp directories. The absence of a local script cannot establish native widget compatibility.

The CPU allowlist catalog confirmed AnimaBoosterLoader, AnimaTeaCache, BlackwellPredictiveStepCache, BlackwellSage3Patch, FaceDetailer, ImageUpscaleWithModel, LoraLoader, SaveImageAdvanced and UltralyticsDetectorProvider. Discovery cannot demonstrate that SageAttention or a cache was dispatched.

### Step presets

Partial. The inspector can update and undo the three fixed-schedule step counts as one edit on the recognized FaceDetailer chain. It declines duplicate detectors, linked steps and unknown widget layouts. Alternate detector filenames, bypasses, random-seed widgets or custom stage logic need the original frontend.

## V4 evidence

| Capability | State | Boundary |
|---|---|---|
| Anima through ComfyUI | Implemented for the tested fixture | Two Rust release submissions. Same graph and final PNG SHA-256 as the Python client for 70300 and 70301. |
| Native base generation | Partial | sd.cpp loopback contract only. Native runtime, SM120 build, real V5 and LoRA interactions pending. |
| Full 64-bit seeds | Partial across engines | ComfyUI retains u64. The sd.cpp adapter refuses values above i64::MAX. |
| Custom detailers and upscale | Compatible via ComfyUI | Executed through the original backend. Outside sd.cpp base-image scope. |
| JavaScript extensions | Compatible via original frontend fallback | No native privileges added. Per-extension UI parity and real frontend round trip remain unverified. |
| Window overhead | Pending | Run matched Brave, WebView2 and wgpu trials before ranking clients. |
