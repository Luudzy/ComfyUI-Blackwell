# Native UI roadmap

| Milestone | Current evidence | Next acceptance check |
|---|---|---|
| NUI-001 · Audit | Installed frontend 1.61.17, local server and initial licenses checked | Inventory actual extension hooks and browser process baselines |
| NUI-002 · Client | Compiled Windows executable, API queue, duplicate generation with cache disabled, PNG replay | Execute the full V5 graph and verify cache, preview and error behavior |
| NUI-003 · Canvas | Pan, zoom, links, multi-select, drag, inspector | Port hit testing, connection editing, minimap and visual comparison |
| NUI-004 · Documents | JSON and PNG import, copy-only JSON export, undo and redo for initial edits | Real frontend round trips including groups, subgraphs and reroutes |
| NUI-005 · Extensions | External original UI and experimental WebView2 shell | Inspect node hooks, widgets and permissions with an isolated backend |
| NUI-006 · Performance | Demand-driven frames, bounded live thumbnail and tested RGB decoding | Measure idle, minimized, active, VRAM pressure and overlapping generation |
| NUI-007 · Integration | Separate executable for a running backend | Local lifecycle management, log redaction, profile launch, clean shutdown |
| NUI-008 · Validation | Eleven Rust tests and four headless 64-job series | Same-window comparisons with Brave and WebView2, soak, assistive tech, DPI and multiple displays |

The stable frontend remains available at every milestone. A smaller process footprint cannot substitute for parity.

## V4 update

NUI-002 and NUI-007 now include two release builds and the complete ComfyUI API fixture on the RTX 5060. NUI-004 and NUI-008 still need a real frontend round trip and window comparisons. Keep the optional sd.cpp adapter independent. First compare V5 base renders at 832 × 1216 with explicit Qwen3, VAE and LoRA manifests and matched sampler settings. Only then study allocator reuse, graphs, attention and Spectrum on the native backend. No parity claim for downstream refinements.
