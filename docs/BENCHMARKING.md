# Benchmarking

Scripts are in `benchmarks/blackwell`. Use only non-sensitive workflows. Models are not distributed; obtain them from their official pages under their licenses.

- `run_ws.py <base> <api.json> <seeds> [outdir]`: runs a workflow over websocket, records per-node timing and saves images.
- `compare_dirs.py`: per-image PSNR/identical comparison of two output folders.
- `ui_probe.py`, `cpu_sampler.py`, `gpu_latency_probe.py`, `mem_monitor.py`, `browser_probe.py`: responsiveness and memory probes.

Method: separate cold and warm runs, at least 3 same-seed runs per configuration, change one thing at a time, compare images, classify (E0/E1/E2/E3/R). Record hardware, driver, torch, CUDA, commit and flags with each result.
