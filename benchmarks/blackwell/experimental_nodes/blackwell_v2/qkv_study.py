"""One Anima self-attention layer. Keep the original norm, RoPE and attention path."""
from contextvars import ContextVar
import logging
from types import SimpleNamespace

import torch


_ACTIVE = ContextVar("blackwell_qkv_probe", default=None)


def packed_weights(layer, x):
    # Materialize through the same cast/LoRA/offload context as Comfy Linear.
    import comfy.ops as ops
    from comfy_kitchen.backends import cuda as ck

    size = layer.n_heads * layer.head_dim
    combined = x.new_empty((3 * size, size))
    for dest, part in zip(combined.chunk(3), (layer.q_proj, layer.k_proj, layer.v_proj)):
        with ops.CastBiasWeightContext(part, x, offloadable=True) as (weight, bias):
            if (bias is not None or weight.shape != dest.shape or weight.dtype != x.dtype
                    or weight.device != x.device or type(weight) not in (torch.Tensor, torch.nn.Parameter)):
                return None
            dest.copy_(weight)
    return ck.quantize_int8_rowwise(combined)


def split_and_normalize(original, layer, x, projected, rope_emb, opts):
    # Borrow upstream compute_qkv without rebinding any shared submodule.
    q, k, v = projected.chunk(3, dim=-1)
    view = SimpleNamespace(q_proj=lambda _: q, k_proj=lambda _: k, v_proj=lambda _: v,
                           n_heads=layer.n_heads, head_dim=layer.head_dim, is_selfattn=True,
                           q_norm=layer.q_norm, k_norm=layer.k_norm, v_norm=layer.v_norm)
    return original.__func__(view, x, None, rope_emb, opts)


class State:
    def __init__(self, model, profile):
        self.model, self.profile = model, profile
        self.key = self.packed = None
        self.calls = self.packs = self.bypass = self.size = 0

    def resolve(self, layer, x, pack=packed_weights):
        patcher = getattr(self.model, "current_patcher", None)
        rev = getattr(patcher, "patches_uuid", None)
        if rev is None or getattr(patcher, "current_hooks", None):
            self.key = self.packed = None
            return None
        key = (id(patcher), rev, id(layer), x.device, x.dtype, x.shape)
        if self.key != key:
            self.packed = None
            self.key = None
            result = pack(layer, x)
            if result is None:
                return None
            self.packed = result
            self.key = key
            self.size = sum(w.nbytes for w in result)
            self.packs += 1
        return self.packed


def specialize(layer):
    original = layer.compute_qkv

    def project(x, context=None, rope_emb=None, transformer_options=None):
        state = _ACTIVE.get()
        opts = transformer_options or {}
        parts = (layer.q_proj, layer.k_proj, layer.v_proj)
        if (state is None or not torch.is_inference_mode_enabled() or layer.training or not layer.is_selfattn
                or not x.is_cuda or x.dtype != torch.float16 or x.ndim != 3 or x.shape[-1] != 2048
                or (context is not None and context is not x) or torch.is_autocast_enabled("cuda")
                or opts.get("patches") or opts.get("patches_replace")
                or any(m.bias is not None or m._forward_hooks or m._forward_pre_hooks for m in parts)):
            packed = None
        else:
            packed = state.resolve(layer, x)
        if packed is None:
            if state is not None:
                state.bypass += 1
            return original(x, context, rope_emb, opts)
        from comfy_kitchen.backends import cuda as ck
        from comfy.ops import run_every_op

        run_every_op()
        flat = x.reshape(-1, x.shape[-1])
        if state.profile and state.calls == 0:
            activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            with torch.profiler.profile(activities=activities) as trace:
                y = ck.int8_linear(flat, *packed, out_dtype=x.dtype)
                torch.cuda.synchronize()
            events = [e.name.lower() for e in trace.events() if str(e.device_type).endswith("CUDA")]
            ref = torch.cat([m(x) for m in parts], dim=-1).view_as(y)
            err = (y.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-9)
            if not torch.isfinite(err):
                raise ValueError("Non-finite projection")
            logging.info("Blackwell W8 trace rows=%d events=%d quant=%d cutlass_i8=%d l2=%.7f", flat.shape[0],
                         len(events), sum("quantize_int8_rowwise" in n for n in events),
                         sum("cutlass" in n and "visitoria" in n for n in events), err.item())
        else:
            y = ck.int8_linear(flat, *packed, out_dtype=x.dtype)
        state.calls += 1
        return split_and_normalize(original, layer, x, y.view(*x.shape[:-1], -1), rope_emb, opts)

    return project


def sampler():
    first = True

    def sample(executor, model_wrap, sigmas, extra_args, *args, **kwargs):
        nonlocal first
        options = extra_args["model_options"]
        if (len(executor.wrappers) != 1 or "model_function_wrapper" in options
                or "multigpu_thread_pool" in options or _ACTIVE.get() is not None):
            return executor(model_wrap, sigmas, extra_args, *args, **kwargs)
        state = State(model_wrap.inner_model, first)
        token = _ACTIVE.set(state)
        try:
            result = executor(model_wrap, sigmas, extra_args, *args, **kwargs)
            first = False
            return result
        finally:
            _ACTIVE.reset(token)
            state.key = state.packed = None
            logging.info("Blackwell W8 calls=%d packs=%d bypass=%d bytes=%d",
                         state.calls, state.packs, state.bypass, state.size)
    return sample
