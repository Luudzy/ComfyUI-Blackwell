"""Incremental candidate selection with a Pareto frontier over (error, time saved, VRAM saved).

Layers are added from the cheapest accuracy cost per unit of compute saved. Accumulated error is estimated as the
root-sum-square of single-layer end-to-end errors, which assumes independent errors: it is only a ranking heuristic and
every candidate must be validated end to end. Speedup and weight sizes are inputs (measure them per GEMM signature).

Usage: python pareto.py <sensitivity_report.json> <out.json> [--speedup 2.0] [--steps 20]
"""
import argparse
import json
import math

BF16_BYTES, FP4_BYTES = 2.0, 0.5625  # 4-bit values + 1 fp8 scale per 16


def layer_costs(row, speedup, params):
    gflop = row["gflop_per_pass"]
    return {"time_saved": gflop * (1 - 1 / speedup(row)), "vram_saved": params[row["role"]] * (BF16_BYTES - FP4_BYTES) / 2**20}


def incremental(rows, speedup, params, steps=20, max_error=None):
    """Return candidate sets built by adding layers in order of error per unit of time saved."""
    usable = [r for r in rows if "e2e_rel_err" in r and "gflop_per_pass" in r]
    for r in usable:
        r["_c"] = layer_costs(r, speedup, params)
    usable.sort(key=lambda r: r["e2e_rel_err"] ** 2 / max(r["_c"]["time_saved"], 1e-12))
    cands, sq, ts, vs, chosen = [], 0.0, 0.0, 0.0, []
    stride = max(1, len(usable) // steps)
    for i, r in enumerate(usable, 1):
        chosen.append(r["layer"])
        sq += r["e2e_rel_err"] ** 2
        ts += r["_c"]["time_saved"]
        vs += r["_c"]["vram_saved"]
        if i % stride == 0 or i == len(usable):
            err = math.sqrt(sq)
            if max_error is None or err <= max_error:
                cands.append({"n_layers": i, "est_error": err, "time_saved_gflop": ts, "vram_saved_mib": vs, "layers": list(chosen)})
    return cands


def pareto(cands):
    """Drop dominated candidates: lower error, more time saved and more VRAM saved are better."""
    front = []
    for a in cands:
        dominated = any(b is not a and b["est_error"] <= a["est_error"] and b["time_saved_gflop"] >= a["time_saved_gflop"] and
                        b["vram_saved_mib"] >= a["vram_saved_mib"] and (b["est_error"], -b["time_saved_gflop"], -b["vram_saved_mib"]) !=
                        (a["est_error"], -a["time_saved_gflop"], -a["vram_saved_mib"]) for b in cands)
        if not dominated:
            front.append(a)
    return front


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("out")
    ap.add_argument("--speedup", type=float, default=2.0, help="assumed NVFP4 GEMM speedup; replace with a measured per-signature table")
    ap.add_argument("--steps", type=int, default=20)
    a = ap.parse_args()
    from sensitivity_report import ROLE_DIMS
    params = {k: o * i for k, (o, i) in ROLE_DIMS.items()}
    rows = json.load(open(a.report))["layers"]
    cands = incremental(rows, lambda r: a.speedup, params, a.steps)
    json.dump({"assumed_speedup": a.speedup, "candidates": cands, "pareto": pareto(cands)}, open(a.out, "w"), indent=1)
    print(len(cands), "candidates,", len(pareto(cands)), "on the frontier")


if __name__ == "__main__":
    main()
