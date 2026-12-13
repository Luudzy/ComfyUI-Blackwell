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
