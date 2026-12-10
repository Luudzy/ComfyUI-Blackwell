# Blackwell inference benchmarks

The benchmark runs the normal prompt validator and executor with the official node
registry, RAM pressure cache, model loaders, sampler, VAE and SaveImage. It uses
a headless PromptServer instance without listening on a network port. Assets,
preview image generation, partner nodes and custom nodes are disabled.

## Reproduce the Anima baseline on Windows

From the Blackwell checkout, using a Python environment with its upstream
requirements and CUDA-enabled PyTorch installed:

```powershell
$repo = (Get-Location).Path
$python = "$repo/.venv/Scripts/python.exe"
$models = 'F:/ComfyUI_windows_portable/ComfyUI/models'
$workflow = "$repo/benchmarks/blackwell/anima.json"
if (!(Test-Path "$repo/.upstream/main.py")) { git worktree add --detach "$repo/.upstream" blackwell-upstream-2026-12-10 }
& $python -X utf8 "$repo/benchmarks/blackwell/run.py" --repo "$repo/.upstream" --models $models --workflow $workflow --output "$repo/.blackwell-runs/reference"
& $python -X utf8 "$repo/benchmarks/blackwell/run.py" --repo $repo --models $models --workflow $workflow --output "$repo/.blackwell-runs/candidate"
& $python "$repo/benchmarks/blackwell/compare.py" "$repo/.blackwell-runs/reference/report.json" "$repo/.blackwell-runs/candidate/report.json"
```

Use a new output directory per invocation. The workflow uses the local Anima
OneObsession 29B v1 model and text encoder with the Qwen Image VAE. Select model
files in the API-format workflow before running both sides when the filenames
differ. The benchmark reads models in place and saves images to its output
directory. Use matching seeds in each process. A new seed within the process
forces the sampler and VAE to run while allowing normal caching of upstream nodes.
The report verifies that all requested sampler steps occurred.

## Interpret measurements

- Process cold means the first workflow in a fresh process. The Windows
  filesystem cache is uncontrolled. Startup is recorded separately.
- Process warm means one or more preceding workflows ran in the same process.
  Workflows are sequential. Keep cold and warm samples separate.
- Wall time includes prompt execution, image saving and final CUDA completion.
  Stage wall times are host-observed and may overlap or nest. CUDA events
  measure elapsed time on the compute stream, including dependencies it waits on.
  ER-SDE calls back after its model evaluation and before the solver update.
  The first interval also includes sampler setup. The final solver work is
  reported separately as the tail. Treat the stage breakdown as diagnostic.
- NVML samples are device-wide. Energy integrates sampled board power over
  covered intervals, including background draw. PCIe samples are windowed rates.
  DXGI provides local and non-local usage and budget for the current process.
  PyTorch allocator statistics omit external allocations, including AIMDO,
  and some statistics can be unavailable under CUDA mallocAsync.
- Set `--profile-index 1` in a separate run to collect a warm PyTorch Chrome
  trace. Inspect actual CUDA kernel and memcpy events before attributing time or
  transfers. Profiling changes timing and these runs are excluded by compare.py.
- Pixel hashes are over decoded pixel bytes, allowing comparison across different
  PNG metadata. Nonidentical hashes require further numerical and visual review.
  Confirm representative larger images and patched graphs before enabling an
  optimization by default.


## Additional workloads and traces

Run `anima-lora.json` to cover model-only LoRA application, `anima-1024.json`
for a larger Anima workload, or `noobai-xl.json` for the local SDXL-family
checkpoint. Keep each workload's outputs in a separate directory.

```powershell
& $python "$repo/benchmarks/blackwell/pcie_probe.py"
& $python "$repo/benchmarks/blackwell/bf16_linear_probe.py" --profile
& $python "$repo/benchmarks/blackwell/summarize_trace.py" "$repo/.blackwell-runs/profile/trace-1.json"
& $python "$repo/benchmarks/blackwell/compare_rope.py" "$repo/.upstream" $repo
```

The PCIe probe uses pinned buffers and reports decimal GB/s for each direction
in isolation. Trace kernel groups are inferred from kernel names and durations
can overlap. The RoPE probe checks floating-point bits and layout across image
and video inputs, then alternates upstream and candidate timing batches.


`anima-vae-roundtrip.json` adds VAE encode and a second decode to the Anima
workflow. Use it with PyTorch Profiler or Nsight Systems for stage attribution.
The following compilation probe checks that an SM120 cubin launches on the GPU.
Run it in a Visual Studio Developer PowerShell with the CUDA Toolkit on PATH.

```powershell
& $python "$repo/benchmarks/blackwell/attention_probe.py" --dtype bf16
New-Item -ItemType Directory -Path "$repo/.blackwell-runs" -Force | Out-Null
nvcc -arch=sm_120 "$repo/benchmarks/blackwell/sm120_probe.cu" -o "$repo/.blackwell-runs/sm120-probe.exe"
cuobjdump --list-elf "$repo/.blackwell-runs/sm120-probe.exe"
& "$repo/.blackwell-runs/sm120-probe.exe"
```
