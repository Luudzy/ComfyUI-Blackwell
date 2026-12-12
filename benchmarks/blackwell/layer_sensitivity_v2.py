"""Layer sensitivity analysis for Anima under simulated NVFP4.

Stage A: per-layer activation statistics and local output error (weight-only / weight+activation, max vs MSE-calibrated).
Stage B: end-to-end denoiser error when a single layer is quantized (held-out seeds and prompts).
Calibration images are synthetic (no personal data). Weights are read from the safetensors file on demand.
Usage: python layer_sensitivity_v2.py <out.json> [--stage a|b|ab] [--blocks a-b] [--restart]

v2 adds resumable checkpoints: per-chunk (stage A) and per-layer (stage B) records are appended to <out>.ckpt/*.jsonl with
their wall time. Re-running the same command resumes; a checkpoint written with a different algorithm version, model file or
calibration set is refused unless --restart is given. Samples producing non-finite outputs are reported and excluded.
"""
import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import safetensors
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from comfy_flags import init_flags  # noqa: E402

init_flags("--disable-dynamic-vram")  # analysis runs without aimdo, which main.py initializes
import nvfp4_sim as sim  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.model_management as mm  # noqa: E402
import nodes  # noqa: E402

ALGO_VERSION = 2

M = os.environ.get("BW_MODELS", "F:/ComfyUI_windows_portable/ComfyUI/models/")
UNET = M + "diffusion_models/oneObsession_anima29BV1.safetensors"
CLIP = M + "text_encoders/oneObsession_anima29BV1_txt.safetensors"
VAE = M + "vae/qwen_image_vae.safetensors"
ROLES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.output_proj", "cross_attn.q_proj",
         "cross_attn.k_proj", "cross_attn.v_proj", "cross_attn.output_proj", "mlp.layer1", "mlp.layer2"]

PROMPTS = [
    "masterpiece, anime illustration, girl in a red coat standing in snow, soft backlight, high contrast",
    "watercolor landscape, pastel palette, low contrast, misty mountains at dawn",
    "1boy, cyberpunk city at night, neon lights, deep shadows, saturated magenta and cyan",
    "flat colors, vector style, cat sleeping on a yellow sofa, bright daylight",
    "dark fantasy, knight in black armor, candlelight, muted brown palette, dramatic lighting",
    "chibi, two characters eating cake at a table, kawaii, white background, soft shading",
    "sketch, monochrome pencil drawing of a lighthouse, high detail",
    "retro 90s anime screenshot, sunset over the sea, orange and purple sky, film grain",
]
RES = [(768, 768), (640, 1024), (1024, 640), (832, 1216)]


def synth_image(i, w, h, rng):
    """Synthetic test image: smooth palette gradients plus random shapes; varied contrast and colors."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    c0, c1 = rng.random(3), rng.random(3)
    t = np.clip((x / w * rng.uniform(0.2, 1) + y / h * rng.uniform(0.2, 1)), 0, 1)[..., None]
    img = c0 * (1 - t) + c1 * t
    for _ in range(rng.integers(3, 12)):
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.03, 0.25) * min(w, h)
        mask = (((x - cx) ** 2 + (y - cy) ** 2) < r * r)[..., None]
        img = np.where(mask, rng.random(3), img)
    contrast = rng.uniform(0.35, 1.0)
    img = 0.5 + (img - 0.5) * contrast
    return torch.from_numpy(np.clip(img, 0, 1)).float()[None]


def encode_all(n_cal, n_val, seed):
    rng = np.random.default_rng(seed)
    clip = comfy.sd.load_clip(ckpt_paths=[CLIP], clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION)
    conds = [nodes.CLIPTextEncode().encode(clip, p)[0] for p in PROMPTS]
    del clip
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE))
    samples = []
    for i in range(n_cal + n_val):
        w, h = RES[i % len(RES)]
        lat = vae.encode(synth_image(i, w, h, rng))
        if lat.dim() == 5:
            lat = lat[:, :, 0]
        samples.append({"split": "cal" if i < n_cal else "val", "prompt": (i * 3 + (0 if i < n_cal else 1)) % len(PROMPTS),
                        "res": (w, h), "latent": lat.cpu(), "seed": 1000 + i, "sigma_frac": [0.95, 0.75, 0.55, 0.35, 0.2, 0.08][i % 6]})
    del vae
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()
    torch.cuda.empty_cache()
    return conds, samples


class Runner:
    def __init__(self, mp, conds):
        self.mp, self.conds = mp, conds
        self.sigmas = comfy.samplers.calculate_sigmas(mp.get_model_object("model_sampling"), "simple", 30)
        self.out = None

    def denoise(self, s):
        sigma = float(self.sigmas[min(int(len(self.sigmas) * (1 - s["sigma_frac"])), len(self.sigmas) - 2)])
        lat = s["latent"].to(mm.get_torch_device())
        if lat.dim() == 4:
            lat = lat.unsqueeze(2)
        gen = torch.Generator("cpu").manual_seed(s["seed"])
        noise = torch.randn(lat.shape, generator=gen).to(lat.device, lat.dtype)
        cond = self.conds[s["prompt"]]
        guider = comfy.samplers.CFGGuider(self.mp)
        guider.set_conds(cond, cond)
        guider.set_cfg(1.0)

        def fn(model, x, sigmas, extra_args=None, callback=None, **kw):
            self.out = model(x, sigmas[0] * x.new_ones([x.shape[0]]), **(extra_args or {})).float().cpu()
            return x

        sampler = comfy.samplers.KSAMPLER(fn)
        guider.sample(noise, lat, sampler, torch.tensor([sigma, 0.0]), seed=s["seed"], disable_pbar=True)
        return self.out


def file_id(path):
    with open(path, "rb") as fh:
        head = fh.read(1 << 20)
    return {"name": os.path.basename(path), "size": os.path.getsize(path), "sha256_head": hashlib.sha256(head).hexdigest()[:16]}


class WeightStore:
    def __init__(self, path):
        self.f = safetensors.safe_open(path, framework="pt")
        self.prefix = "model.diffusion_model." if "model.diffusion_model.blocks.0.mlp.layer1.weight" in self.f.keys() else ""
        self.cache = {}

    def get(self, name):
        if name not in self.cache:
            self.cache[name] = self.f.get_tensor(self.prefix + name + ".weight").cuda()
        return self.cache[name]


def stats(x):
    xf = x.float().flatten()
    amax = xf.abs().max().item()
    rms = xf.pow(2).mean().sqrt().item()
    k = xf.abs()[:: max(1, xf.numel() // 1_000_000)]
    p999 = torch.quantile(k, 0.999).item()
    return {"amax": amax, "rms": rms, "amax_over_rms": amax / max(rms, 1e-12), "p999_over_amax": p999 / max(amax, 1e-12)}


def rel(y, ref):
    d = (y.float() - ref.float())
    return (d.norm() / ref.float().norm().clamp(min=1e-12)).item(), F.cosine_similarity(y.float().flatten(), ref.float().flatten(), dim=0).item()


def load_ckpt(path):
    done = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            rec = json.loads(line)
            if valid_record(rec):
                done[rec["layer"]] = rec
    return done


def valid_record(rec):
    def finite(v):
        return all(math.isfinite(x) for x in (v if isinstance(v, (list, tuple)) else [v]))
    if "stage_c" in rec:
        return bool(rec["stage_c"]) and all(finite([r["amax"], r["rms"]]) for r in rec["stage_c"])
    if "stage_a" in rec:
        return bool(rec["stage_a"]) and all(finite(r["w_max_a_max"]) and finite(r["w_only"]) for r in rec["stage_a"])
    return finite([rec["rel_err"], rec["cosine"], rec["worst_rel_err"]])


def append_ckpt(path, recs):
    with open(path, "a", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")


def stage_a(runner, dm, store, samples, layers, ckdir, chunk=20):
    path = os.path.join(ckdir, "stage_a.jsonl")
    done = load_ckpt(path)
    todo = [n for n in layers if n not in done]
    print("stage A resume:", len(done), "layers already done,", len(todo), "to do", flush=True)
    for i in range(0, len(todo), chunk):
        t0 = time.time()
        part = stage_a_chunk(runner, dm, store, samples, todo[i:i + chunk])
        dt = (time.time() - t0) / len(part)
        append_ckpt(path, [{"layer": n, "stage_a": v, "seconds": dt} for n, v in part.items()])
        store.cache.clear()
        print("stage A", min(i + chunk, len(todo)), "/", len(todo), "sec/layer", round(dt, 1), flush=True)
    done = load_ckpt(path)
    return {n: done[n]["stage_a"] for n in layers if n in done}


def stage_a_chunk(runner, dm, store, samples, layers):
    acc = {n: [] for n in layers}
    wcache = {}
    hooks = []
    for n in layers:
        mod = dm.get_submodule(n)

        def hook(m, inp, out, n=n):
            x = inp[0].reshape(-1, inp[0].shape[-1])
            if x.shape[-1] % 16 or x.shape[0] == 0:
                return
            if n not in wcache:
                w = store.get(n)
                a_w = sim.best_alpha(w)
                wcache[n] = (w.float(), sim.fake_quant(w), sim.fake_quant(w, a_w), a_w)
            wf, wq, wq_mse, a_w = wcache[n]
            xf, ref = x.float(), out.reshape(-1, out.shape[-1]).float()
            xq = sim.fake_quant(x)
            a_x = sim.best_alpha(x[:: max(1, x.shape[0] // 512)])
            xq_mse = sim.fake_quant(x, a_x)
            b = m.bias.float() if getattr(m, "bias", None) is not None else 0
            r = {"x": stats(x), "alpha_w": a_w, "alpha_x": a_x, "tokens": x.shape[0]}
            for tag, xi, wi in (("w_only", xf, wq), ("w_max_a_max", xq, wq), ("w_mse_a_mse", xq_mse, wq_mse)):
                r[tag] = rel(F.linear(xi, wi) + b, ref)
            r["w_rel_err"] = ((wq - wf).norm() / wf.norm()).item()
            acc[n].append(r)
            del xf, ref, xq, xq_mse

        hooks.append(mod.register_forward_hook(hook))
    for s in samples:
        runner.denoise(s)
        torch.cuda.empty_cache()
    for h in hooks:
        h.remove()
    return acc


def stage_c(runner, dm, samples, layers, ckdir):
    """Activation amplitude per layer, per calibration sample and sigma: input for static activation scales."""
    path = os.path.join(ckdir, "stage_c.jsonl")
    done = load_ckpt(path)
    todo = [n for n in layers if n not in done]
    if todo:
        acc = {n: [] for n in todo}
        hooks = []
        for n in todo:
            def hook(m, inp, out, n=n):
                x = inp[0].float()
                acc[n].append({"amax": x.abs().max().item(), "rms": x.pow(2).mean().sqrt().item(), "tokens": x.shape[-2] if x.dim() > 1 else 1})
            hooks.append(dm.get_submodule(n).register_forward_hook(hook))
        for s in samples:
            runner.denoise(s)
            for n in todo:
                acc[n][-1]["sigma_frac"] = s["sigma_frac"]
        for h in hooks:
            h.remove()
        append_ckpt(path, [{"layer": n, "stage_c": v, "seconds": 0} for n, v in acc.items()])
    done = load_ckpt(path)
    return {n: done[n]["stage_c"] for n in layers if n in done}


def stage_b(runner, dm, store, samples, layers, refs, ckdir):
    path = os.path.join(ckdir, "stage_b.jsonl")
    res = {n: {k: v for k, v in r.items() if k not in ("layer", "seconds")} for n, r in load_ckpt(path).items()}
    print("stage B resume:", len(res), "layers already done", flush=True)
    for n in [n for n in layers if n not in res]:
        t0 = time.time()
        mod = dm.get_submodule(n)

        def hook(m, inp, out, n=n):
            x = inp[0].reshape(-1, inp[0].shape[-1])
            y = F.linear(sim.fake_quant(x), sim.fake_quant(store.get(n)))
            if getattr(m, "bias", None) is not None:
                y = y + m.bias.to(y.dtype)
            y = y.reshape(out.shape).to(out.dtype)
            torch.cuda.empty_cache()
            return y

        h = mod.register_forward_hook(hook)
        errs = [rel(runner.denoise(s), refs[i]) for i, s in enumerate(samples)]
        h.remove()
        res[n] = {"rel_err": float(np.mean([e[0] for e in errs])), "cosine": float(np.mean([e[1] for e in errs])),
                  "worst_rel_err": float(max(e[0] for e in errs))}
        store.cache.pop(n, None)
        if valid_record(res[n]):
            append_ckpt(path, [{"layer": n, **res[n], "seconds": time.time() - t0}])
        else:
            print("INVALID (non-finite) result, not checkpointed:", n, flush=True)
            res.pop(n)
        print(n, res.get(n), round(time.time() - t0, 1), "s", flush=True)
    return res


def main():  # noqa: C901
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--stage", default="ab")
    ap.add_argument("--clip", default=None, help="text encoder file; default is the one bundled with the 29B V1 checkpoint")
    ap.add_argument("--unet", default=None, help="diffusion model file; default is the Anima 29B V1 checkpoint")
    ap.add_argument("--blocks", default="auto")
    ap.add_argument("--roles", default=",".join(ROLES))
    ap.add_argument("--n-cal", type=int, default=12)
    ap.add_argument("--n-val", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--encode-only", action="store_true")
    ap.add_argument("--restart", action="store_true", help="discard an existing checkpoint with a different identity")
    a = ap.parse_args()
    global UNET, CLIP
    if a.unet:
        UNET = a.unet
    if a.clip:
        CLIP = a.clip
    if a.blocks == "auto":
        with safetensors.safe_open(UNET, framework="pt") as sf:
            nblocks = 1 + max(int(k.split("blocks.")[1].split(".")[0]) for k in sf.keys() if ".blocks." in k)
        a.blocks = f"0-{nblocks - 1}"
    b0, b1 = map(int, a.blocks.split("-"))
    layers = [f"blocks.{b}.{r}" for b in range(b0, b1 + 1) for r in a.roles.split(",")]
    t0 = time.time()
    cache = a.out + f".inputs{a.n_cal}-{a.n_val}-{a.seed}-{hashlib.sha256(CLIP.encode()).hexdigest()[:6]}.pt"
    if a.encode_only:
        torch.save(encode_all(a.n_cal, a.n_val, a.seed), cache)
        return
    if not os.path.exists(cache):
        subprocess.run([sys.executable, os.path.abspath(__file__), a.out, "--encode-only", "--clip", CLIP, "--n-cal", str(a.n_cal), "--n-val", str(a.n_val), "--seed", str(a.seed)], check=True)
    conds, samples = torch.load(cache, weights_only=False)
    ckdir = a.out + ".ckpt"
    ident = {"algo_version": ALGO_VERSION, "model": file_id(UNET), "inputs": hashlib.sha256(open(cache, "rb").read()).hexdigest()[:16],
             "n_cal": a.n_cal, "n_val": a.n_val, "seed": a.seed}
    os.makedirs(ckdir, exist_ok=True)
    idpath = os.path.join(ckdir, "identity.json")
    if os.path.exists(idpath) and json.load(open(idpath)) != ident:
        if not a.restart:
            raise SystemExit(f"checkpoint identity differs from this run ({idpath}); use --restart to discard it")
        for fn in os.listdir(ckdir):
            os.remove(os.path.join(ckdir, fn))
    json.dump(ident, open(idpath, "w"), indent=1)
    mp = comfy.sd.load_diffusion_model(UNET)
    dm = mp.model.diffusion_model
    runner, store = Runner(mp, conds), WeightStore(UNET)
    cal = [s for s in samples if s["split"] == "cal"]
    val = [s for s in samples if s["split"] == "val"]
    report = {"meta": {"algo_version": ALGO_VERSION, "unet": file_id(UNET), "torch": torch.__version__, "n_cal": len(cal), "n_val": len(val), "seed": a.seed,
                       "git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
                       "cal": [{k: v for k, v in s.items() if k != "latent"} for s in cal], "val": [{k: v for k, v in s.items() if k != "latent"} for s in val]}}
    if "a" in a.stage:
        report["stage_a"] = stage_a(runner, dm, store, cal, layers, ckdir)
        print("stage A done", round(time.time() - t0), "s", flush=True)
        json.dump(report, open(a.out, "w"))
    if "c" in a.stage:
        report["stage_c"] = stage_c(runner, dm, cal, layers, ckdir)
        json.dump(report, open(a.out, "w"))
    if "b" in a.stage:
        refs = [runner.denoise(s) for s in val]
        bad = [i for i, r in enumerate(refs) if not torch.isfinite(r).all()]
        if bad:
            print("non-finite reference outputs for validation samples", bad, "- excluded", flush=True)
            val = [s for i, s in enumerate(val) if i not in bad]
            refs = [r for i, r in enumerate(refs) if i not in bad]
        report["stage_b"] = stage_b(runner, dm, store, val, layers, refs, ckdir)
    report["meta"]["seconds"] = round(time.time() - t0)
    json.dump(report, open(a.out, "w"))



if __name__ == "__main__":
    main()
