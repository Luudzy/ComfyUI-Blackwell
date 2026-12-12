"""Summarise calib_server.py output and write a stage_c style amax file for make_nvfp4_v5.py --amax.
Usage: python calib_analyze.py calib.json out_amax.json [--stat amax|p9999] [--old sensitivity_v5turbo_mlp.json]
The amax per layer is the maximum of --stat over every recorded call (all steps, main sampler and Detailer crops).
Prints, per layer, the old calibration amax against the real one and how many real calls exceed margin x old amax.
"""
import argparse
import json
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("calib")
ap.add_argument("out")
ap.add_argument("--stat", default="amax")
ap.add_argument("--old")
a = ap.parse_args()
d = json.load(open(a.calib))
i = d["fields"].index(a.stat)
rec = d["records"]
tok = sorted({r["tokens"] for r in rec})
print("records", len(rec), "token classes", tok[:12], "forwards", max(r["fwd"] for r in rec) + 1)
amax = defaultdict(float)
main_amax = defaultdict(float)
for r in rec:
    for key, layer in (("l1", "layer1"), ("l2", "layer2")):
        name = f"blocks.{r['block']}.mlp.{layer}"
        amax[name] = max(amax[name], r[key][i])
        if r["tokens"] > 3000:
            main_amax[name] = max(main_amax[name], r[key][i])
old = {}
if a.old:
    old = {k: max(x["amax"] for x in v) for k, v in json.load(open(a.old))["stage_c"].items()}
print("layer  real_all  real_main  old  ratio_real/old")
for k in sorted(amax, key=lambda s: (int(s.split(".")[1]), s)):
    o = old.get(k)
    print(k, round(amax[k], 2), round(main_amax[k], 2), None if o is None else round(o, 2), None if o is None else round(amax[k] / o, 2))
json.dump({"stage_c": {k: [{"amax": v}] for k, v in amax.items()}}, open(a.out, "w"))
