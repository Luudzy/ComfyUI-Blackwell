# Overnight checkpoint

## 2026-12-13

Use DEVELOPMENT-CHECKPOINT.md for the active V3 instructions. All V2 and V3 on-disk results remain in place. Native02 is an incomplete warmup and cannot provide timing evidence. Do not terminate a process merely because it occupies a port. Verify its ownership and creation time.

## Historical checkpoint

- Updated: 2026-12-11T03:38:40.254Z
- Branch: blackwell-real-workflow, commit 7ddecb763
- Runtime: `.venv` torch 2.12.1+cu130, Python 3.13.12, kitchen 0.2.43 (main, untouched). `.venv-exp` torch 2.14.1, triton-windows 3.8.0.post29, sageattn3 (experiments only, git-excluded).
- Current: Idle. Everything proven is committed. Remaining ideas are each at most 2–3% of the workflow.
- Next exact action: Optional: fuse the fp32→fp16 copy after AdaLN (needs a kernel with fp16 output), gelu fusion, cold-start trimming (50.6 s vs 43.8 s warm), interface probes on the user's own browser profile.
- Processes: experimental servers use port 8190 only; kill with the netstat PID on that port. Never touch 8189.

## Proven
- Upscaler fp16 + channels_last: E1, nodes_upscale_model.py (6.1 → 3.0 s).
- `--fast fp16_accumulation`: E2, sampler −24%.
- `--use-ck-attention` (Kitchen INT8): E2, cosine 0.9999 per op, a further −9% total. Workflow 73.1 s → ~51 s.
- Profile launcher: `blackwell_profile.bat QUALITY|BALANCED`.

## Rejected
- torch.compile via Anima Booster (graph breaks on Kitchen ext, shape error). FP8 matmul (81 vs 76 TFLOPS fp16 acc). SageAttention 3 FP4 (visible quality loss, needs torch 2.14.1). torch 2.14.1 (~5% slower). LoRA overhead (none). Memory policy (weights resident, PCIe idle). UI backend (not the cause).

## Reproduce
- Workflow API json: scratchpad real_api.json (sanitized, derived from user/default/workflows/adfsag.json with prompts replaced; regenerate with the converter logic in session history if lost).
- `python benchmarks/blackwell/run_ws.py http://127.0.0.1:8190 <api.json> 301,302,303 <outdir>`; compare with `compare_dirs.py`.
- Start experimental server: `.venv/Scripts/python.exe main.py --port 8190 --fast fp16_accumulation --use-ck-attention`.

## Rollback
- `git checkout blackwell`; delete `.venv-exp` freely. Launch without flags to get the original behavior (upscaler change is E1).
