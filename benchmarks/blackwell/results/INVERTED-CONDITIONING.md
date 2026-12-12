# Inverted conditioning in generated benchmark workflows (found 2026-12-12)

**Defect.** make_daily_workflow.py assigned the neutral positive and negative prompts to CLIPTextEncode nodes in ascending node-id order. In the daily workflow the lower id (3) feeds the *negative* input and id 5 feeds the *positive* input, so the affected daily workflows (KSampler, FaceDetailer, EyeDetailer) ran with the two prompts swapped. The user's own workflows were never modified. Fixed at the source: prompts are now assigned by following the positive/negative links (workflow_audit.py, tests in tests-unit/blackwell_test/test_workflow_audit.py); run_ws.py refuses workflows that read the other way.

**Consequence.** Isolated fixed-cost comparisons remain useful, but the image distribution changed: many seeds produced no detectable face (Detailers skipped, short totals), some eye detector scores were near 0.4, and cache/NVFP4/step-count quality numbers were measured on those images.

| Result | Status |
|---|---|
| baseline_v5turbo_2026-12-11 (Portable/QUALITY/BALANCED medians) | affected: totals mixed seeds with and without Detailers; use only the per-node stage times |
| nvfp4_static_v1 (46/12-layer W4A4, recalibration e12r, calib_real) | quality verdicts affected (e12r calibration used inverted-conditioning activations); e12s uses amax from the sensitivity sweep. The corrected run5 stopped during its first measured prompt |
| teacache_ksampler_v2, TeaCache K/Face sweeps, the 21.1 s held-out result, eye-refinement losses on 421/415 | affected; superseded by results/*_fixed* |
| adaptive_steps_v1, perceptual_st*.json, perceptual_pc_hold/tcKF, detector_margin_v1/tcKF*, predictive_cache_v1, detailer_profile_v1 | affected |
| sensitivity_anima_v1, sensitivity_v5turbo_mlp (own prompts), GEMM/kernel microbenchmarks, PNG compression equality, RRDBNet autocast probe, weights comparison | not affected |

Raw files are kept unchanged; this note is their limitation. The corrected re-validation is in results/perceptual_fixed_*.json, results/detector_margin_fixed_*.json and OVERNIGHT-HYPERSPEED-REPORT.md.

## Recovery on 2026-12-12

All 18 local daily API graphs had the benchmark negative on the positive link. This proves the defect in those files. Treat results without retained prompt metadata as suspect where the same converter was used. The defect alone does not establish the cause of a quality or timing change.

Run recover_dm.py on the original dm folder to reproduce the checks. All 32 measured prompts in run2 (431–438, four variants) and the warmup finished. All 30 measured prompts in run4 (415, 421, 441–448, three variants) and the warmup finished. The 192 PNGs passed CRC, full decode, shape and embedded graph checks including all seeds. Server completion lines, sampler progress, timings, crop logs and VAE decode counts were checked against the execution order. Historical API history was unavailable after shutdown. Run3 overwrote the run2 warmup copies with the same graph and seed. Original warmup bytes cannot be attributed uniquely. Run5 has two submissions, one completed warmup, an empty measured log and no measured final PNG. Never treat a DONE marker as proof.

Run4 corrected the texts but used grouped runs with two extra diagnostic image saves. With one face and two eye refinements, eight matched seeds gave 50.095 s median for BALANCED and 41.655 s for K 0.20 / Face 0.25. The other two seeds had only one eye refinement. K 0.25 / Face 0.20 lost face refinement on 441. Both candidates remain E3. No detector thresholds were lowered for run4. These numbers are separate from the new alternating baseline.

The 29BV1 stage A still has 3,200 records across 400 layers. V5 Turbo retains 56 MLPs in each of stages B and C. No sweep was rerun.
