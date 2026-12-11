"""Turn a layer_sensitivity.py result into JSON, CSV and HTML reports.

Usage: python sensitivity_report.py <result.json> <out_prefix>
Tiers are relative (quantiles of the end-to-end denoiser error), not absolute quality thresholds; they pick candidates
for validation, never a final configuration. Local error alone is not used to rank layers.
"""
import csv
import html
import json
import re
import sys
from statistics import mean

TIERS = [("tolerant", 0.25, "nvfp4"), ("moderate", 0.60, "nvfp4 (validate)"), ("sensitive", 0.90, "bf16/fp16"), ("unsuitable", 1.01, "bf16")]


# (out_features, in_features) of the Anima linears
ROLE_DIMS = {"self_attn.q_proj": (2048, 2048), "self_attn.k_proj": (2048, 2048), "self_attn.v_proj": (2048, 2048), "self_attn.output_proj": (2048, 2048),
             "cross_attn.q_proj": (2048, 2048), "cross_attn.k_proj": (2048, 1024), "cross_attn.v_proj": (2048, 1024), "cross_attn.output_proj": (2048, 2048),
             "mlp.layer1": (8192, 2048), "mlp.layer2": (2048, 8192)}


def spearman(a, b):
    def ranks(v):
        order = sorted(range(len(v)), key=v.__getitem__)
        r = [0.0] * len(v)
        for i, j in enumerate(order):
            r[j] = i
        return r
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    if n < 3:
        return None
    ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else None


def build(res):
    sa, sb = res.get("stage_a", {}), res.get("stage_b", {})
    cal = res["meta"].get("cal", [])
    rows = []
    for name in sorted(set(sa) | set(sb), key=lambda n: (int(re.search(r"blocks\.(\d+)", n).group(1)), n)):
        m = re.match(r"blocks\.(\d+)\.(.+)", name)
        row = {"layer": name, "block": int(m.group(1)), "role": m.group(2)}
        if name in sa and sa[name]:
            a = sa[name]
            row.update(local_rel_err=mean(r["w_max_a_max"][0] for r in a), local_cos=mean(r["w_max_a_max"][1] for r in a),
                       local_w_only=mean(r["w_only"][0] for r in a), mse_gain=mean(r["w_max_a_max"][0] - r["w_mse_a_mse"][0] for r in a),
                       amax_over_rms=max(r["x"]["amax_over_rms"] for r in a), tokens=a[0]["tokens"])
            out_f, in_f = ROLE_DIMS[m.group(2)]
            row["gflop_per_pass"] = 2 * a[0]["tokens"] * in_f * out_f * 1e-9
        if name in sb:
            row.update(e2e_rel_err=sb[name]["rel_err"], e2e_worst=sb[name]["worst_rel_err"], e2e_cos=sb[name]["cosine"])
        rows.append(row)
    return rows


def tiers(rows):
    errs = sorted(r["e2e_rel_err"] for r in rows if "e2e_rel_err" in r)
    for r in rows:
        if "e2e_rel_err" not in r:
            r["tier"], r["recommended"] = "unmeasured", "bf16"
            continue
        q = sum(e <= r["e2e_rel_err"] for e in errs) / len(errs)
        for t, lim, rec in TIERS:
            if q <= lim:
                r["tier"], r["recommended"] = t, rec
                break
        if "local_rel_err" in r and r["local_rel_err"] > 0:
            r["e2e_over_local"] = r["e2e_rel_err"] / r["local_rel_err"]


def summarize(rows, res):
    both = [r for r in rows if "e2e_rel_err" in r and "local_rel_err" in r]
    out = {"meta": res["meta"], "layers": len(rows), "with_e2e": sum("e2e_rel_err" in r for r in rows),
           "spearman_local_vs_e2e": spearman([r["local_rel_err"] for r in both], [r["e2e_rel_err"] for r in both]) if both else None,
           "alpha_never_helps": all(r.get("mse_gain", 0) <= 1e-6 for r in rows if "mse_gain" in r) if any("mse_gain" in r for r in rows) else None}
    by = {}
    for key in ("role", "block"):
        g = {}
        for r in rows:
            if "e2e_rel_err" in r:
                g.setdefault(r[key], []).append(r["e2e_rel_err"])
        by[key] = {str(k): {"mean": mean(v), "max": max(v), "n": len(v)} for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))}
    out["by_role"], out["by_block"] = by["role"], by["block"]
    ranked = sorted((r for r in rows if "e2e_rel_err" in r), key=lambda r: r["e2e_rel_err"])
    out["most_tolerant"] = [r["layer"] for r in ranked[:20]]
    out["most_sensitive"] = [r["layer"] for r in ranked[-20:][::-1]]
    sig = res["meta"].get("cal", [])
    if sig and any("local_rel_err" in r for r in rows):
        out["note_timestep"] = "per-sample local errors are not stored per sigma in this result version"
    return out


def write_html(path, rows, summ):
    cols = ["layer", "tier", "recommended", "e2e_rel_err", "e2e_cos", "local_rel_err", "e2e_over_local", "amax_over_rms", "tokens", "gflop_per_pass"]
    def cell(v):
        return html.escape(f"{v:.4g}" if isinstance(v, float) else str(v if v is not None else ""))
    body = "".join("<tr>" + "".join(f"<td>{cell(r.get(c))}</td>" for c in cols) + "</tr>" for r in sorted(rows, key=lambda r: -r.get("e2e_rel_err", -1)))
    roles = "".join(f"<tr><td>{html.escape(k)}</td><td>{v['mean']:.4g}</td><td>{v['max']:.4g}</td><td>{v['n']}</td></tr>" for k, v in summ["by_role"].items())
    doc = f"""<!doctype html><meta charset=utf-8><title>Anima NVFP4 sensitivity</title>
<style>body{{font:14px sans-serif;margin:2em}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:2px 8px;text-align:right}}td:first-child{{text-align:left}}</style>
<h1>Anima layer sensitivity (simulated NVFP4)</h1>
<p>Layers: {summ['layers']} (end-to-end measured: {summ['with_e2e']}). Spearman(local, end-to-end) = {summ['spearman_local_vs_e2e']}. Tiers are relative quantiles, not quality thresholds.</p>
<h2>By projection type</h2><table><tr><th>role<th>mean e2e err<th>max<th>n</tr>{roles}</table>
<h2>Layers (most sensitive first)</h2><table><tr>{''.join(f'<th>{c}' for c in cols)}</tr>{body}</table>"""
    open(path, "w", encoding="utf-8").write(doc)


def main():
    res = json.load(open(sys.argv[1]))
    prefix = sys.argv[2]
    rows = build(res)
    tiers(rows)
    summ = summarize(rows, res)
    json.dump({"summary": summ, "layers": rows}, open(prefix + ".json", "w"), indent=1)
    cols = sorted({k for r in rows for k in r})
    with open(prefix + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    write_html(prefix + ".html", rows, summ)
    print(json.dumps({k: summ[k] for k in ("layers", "with_e2e", "spearman_local_vs_e2e", "alpha_never_helps")}))


if __name__ == "__main__":
    main()
