# ComfyUI Blackwell Edition

## Current checkpoint

- Windows RTX 5060 SM120, 8,151 MiB WDDM, PCIe 3.0 ×8.
- Upstream snapshot 7569d1c5784e256e2c2b57a1d8aad0adc380bd37, tag blackwell-upstream-2026-12-10.
- Local branch blackwell. Detached upstream checkout shares Git history.
- Local GPU runtime uses PyTorch 2.12.1+cu130, AIMDO 0.6.2, Kitchen 0.2.43.
- Phase 1 source audit completed for the requested modules. Phase 2 harness and
  on-device validation in progress. Phase 3+ decisions depend on measured traces.

See [benchmark usage](benchmarks/blackwell/README.md). The project's audit and
roadmap live in the dedicated ComfyUI Blackwell Edition area of the Ludy vault.
