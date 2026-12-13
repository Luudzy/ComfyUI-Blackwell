"""Anima-only projection experiment. No denoising steps are skipped."""
import functools
import logging

import torch


class SamplerKV:
    def __init__(self, capacity):
        self.capacity = capacity
        self.peak = self.hits = self.misses = self.bypass = 0
        self.pairs = {}
        self.reset()

    def reset(self):
        self.pairs.clear()
        self.used = 0
        self.key = self.snapshot = self.frame = None

    def __call__(self, apply, args):
        model = getattr(apply, "__self__", None)
        patcher = getattr(model, "current_patcher", None)
        x, t, cond = args["input"], args["timestep"], args["c"]
        opts = cond.get("transformer_options", {})
        ids = tuple(opts.get("uuids", ()))
        cfg = tuple(args.get("cond_or_uncond", ()))
        revision = getattr(patcher, "patches_uuid", None)
        if (not torch.is_inference_mode_enabled() or type(model).__name__ != "Anima"
                or not ids or len(ids) != len(cfg) or revision is None
                or "control" in cond or opts.get("patches") or opts.get("patches_replace")
                or getattr(patcher, "current_hooks", None) or torch.is_autocast_enabled(x.device.type)):
            self.reset()
            self.bypass += 1
            return apply(x, t, **cond)
        identity = (id(model), id(patcher), revision, ids, cfg, x.shape, x.dtype, x.device)
        if self.key != identity:
            self.reset()
            self.key = identity
        local = dict(cond, transformer_options=dict(opts, blackwell_kv=self))
        try:
            return apply(x, t, **local)
        finally:
            self.frame = None

    def match(self, context):
        # One comparison per model call, after Comfy casts the text context.
        if self.frame is not None:
            return self.frame is context
        if context.nbytes > self.capacity:
            return False
        old = self.snapshot
        if (old is None or old.shape != context.shape or old.dtype != context.dtype or old.device != context.device
                or not torch.equal(old.view(torch.uint8), context.contiguous().view(torch.uint8))):
            self.pairs.clear()
            self.snapshot = context.clone(memory_format=torch.contiguous_format)
            self.used = context.nbytes
            self.peak = max(self.peak, self.used)
        self.frame = context
        return True


def with_kv(original):
    @functools.wraps(original)
    def project(layer, x, context=None, rope_emb=None, transformer_options=None):
        opts = transformer_options if transformer_options is not None else {}
        state = opts.get("blackwell_kv")
        if (state is None or layer.is_selfattn or layer.training or context is None or opts.get("patches")
                or opts.get("patches_replace") or not state.match(context)):
            return original(layer, x, context, rope_emb, opts)
        key = (layer, x.dtype, x.device)
        if key in state.pairs:
            state.hits += 1
            k, v = state.pairs[key]
            q = layer.q_proj(x).unflatten(-1, (layer.n_heads, layer.head_dim))
            return layer.q_norm(q), k.clone(), v.clone()
        state.misses += 1
        q, k, v = original(layer, x, context, rope_emb, opts)
        size = k.nbytes + v.nbytes
        if state.used + size <= state.capacity:
            state.pairs[key] = (k.clone(), v.clone())
            state.used += size
            state.peak = max(state.peak, state.used)
        return q, k, v
    return project


def scoped_kv(executor, model_wrap, sigmas, extra_args, *args, **kwargs):
    options = extra_args["model_options"]
    if "model_function_wrapper" in options or "multigpu_thread_pool" in options:
        return executor(model_wrap, sigmas, extra_args, *args, **kwargs)
    state = SamplerKV(64 << 20)
    local = dict(extra_args, model_options=dict(options, model_function_wrapper=state))
    try:
        return executor(model_wrap, sigmas, local, *args, **kwargs)
    finally:
        state.reset()
        logging.info("Blackwell KV hits=%d misses=%d bypass=%d peak_bytes=%d",
                     state.hits, state.misses, state.bypass, state.peak)
