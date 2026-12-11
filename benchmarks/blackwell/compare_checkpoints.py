"""CPU-only comparison of two Anima checkpoints: structure, weight distribution and NVFP4 weight-only error per layer.

Usage: python compare_checkpoints.py <a.safetensors> <b.safetensors> <out.json> [--threads 2]
Structural equality does not imply equal sensitivity; this only reports weight statistics. Activation sensitivity needs layer_sensitivity_v2.py.
"""
import argparse
import hashlib
import json
import os
import re
import sys

import safetensors
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nvfp4_sim as sim  # noqa: E402

LIN = re.compile(r"blocks\.(\d+)\.(self_attn\.(?:q|k|v|output)_proj|cross_attn\.(?:q|k|v|output)_proj|mlp\.layer[12])\.weight$")


def fingerprint(f):
    h = hashlib.sha256()
    for k in sorted(f.keys())[:: max(1, len(list(f.keys())) // 64)]:
        sl = f.get_slice(k)
        h.update(k.encode() + str(sl.get_shape()).encode() + sl.get_dtype().encode())
    return h.hexdigest()[:16]


def stats(w):
    wf = w.float()
    rms = wf.pow(2).mean().sqrt().item()
    q = sim.fake_quant(wf)
    return {"amax": wf.abs().max().item(), "amax_over_rms": wf.abs().max().item() / max(rms, 1e-12),
            "kurtosis": (((wf - wf.mean()) / wf.std()) ** 4).mean().item(), "nvfp4_w_rel_err": ((q - wf).norm() / wf.norm()).item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("out")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    fa, fb = (safetensors.safe_open(p, "pt") for p in (args.a, args.b))
    ka, kb = set(fa.keys()), set(fb.keys())
    blocks = lambda ks: 1 + max(int(m.group(1)) for k in ks for m in [re.search(r"blocks\.(\d+)\.", k)] if m)
    res = {"a": {"file": os.path.basename(args.a), "tensors": len(ka), "blocks": blocks(ka), "fingerprint": fingerprint(fa)},
           "b": {"file": os.path.basename(args.b), "tensors": len(kb), "blocks": blocks(kb), "fingerprint": fingerprint(fb)},
           "shared_tensors": len(ka & kb), "shape_mismatch": [k for k in ka & kb if fa.get_slice(k).get_shape() != fb.get_slice(k).get_shape()], "layers": {}}
    for k in sorted(ka | kb):
        m = LIN.search(k)
        if not m:
            continue
        name = f"blocks.{m.group(1)}.{m.group(2)}"
        res["layers"][name] = {tag: stats(f.get_tensor(k)) for tag, f, ks in (("a", fa, ka), ("b", fb, kb)) if k in ks}
    json.dump(res, open(args.out, "w"), indent=1)
    both = [v for v in res["layers"].values() if "a" in v and "b" in v]
    print(json.dumps({"layers": len(res["layers"]), "in_both": len(both), "a": res["a"], "b": res["b"]}))


if __name__ == "__main__":
    main()
