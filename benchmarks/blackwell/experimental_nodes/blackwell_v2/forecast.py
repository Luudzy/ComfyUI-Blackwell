"""Experimental Anima forecast. All tensor state belongs to one sampling invocation."""
from collections import deque
import logging

import numpy as np
import torch


def coefficients(indices, target, steps, degree, weight=0.25, penalty=0.5):
    """Solve a small ridge problem on CPU. Apply the resulting weights to the features only once."""
    if not (len(indices) >= degree + 2 and indices[-1] < target < steps and penalty > 0 and 0 <= weight <= 1):
        raise ValueError("invalid forecast window")
    ts = np.array([*indices, target], dtype=np.float64)
    if (np.diff(ts) <= 0).any():
        raise ValueError("repeated evaluation")
    basis = np.polynomial.chebyshev.chebvander(2 * ts / steps - 1, degree)
    design = basis[:-1]
    gram = design.T @ design + penalty * np.eye(degree + 1)
    mix = weight * (design @ np.linalg.solve(gram, basis[-1]))
    ratio = (target - indices[-1]) / (indices[-1] - indices[-2])
    mix[-2] -= (1 - weight) * ratio
    mix[-1] += (1 - weight) * (1 + ratio)
    return mix.tolist()


def schedule(steps, degree):
    # A fixed spacing of two. Protect at least the last fifth and never predict twice in succession.
    return range(max(6, degree + 2), (steps * 4) // 5, 2)


def project(values, weights):
    acc = torch.zeros_like(values[0], dtype=torch.float32)
    for h, a in zip(values, weights, strict=True):
        acc.add_(h, alpha=a)
    return acc.to(values[0].dtype)


def head(model, hidden, t, context, shape):
    # The current step's modulation belongs to the current prediction.
    if t.ndim == 1:
        t = t.unsqueeze(1)
    embedding, modulation = model.t_embedder[1](model.t_embedder[0](t).to(context.dtype))
    tokens = model.final_layer(hidden.to(context.dtype), model.t_embedding_norm(embedding),
                               adaln_lora_B_T_3D=modulation)
    return model.unpatchify(tokens)[:, :, :shape[-3], :shape[-2], :shape[-1]]


class Forecast:
    def __init__(self, sigmas, mode, degree=6):
        self.mode, self.degree = mode, degree
        self.steps = len(sigmas) - 1
        self.index = dict(zip(sigmas[:-1], range(self.steps)))
        self.targets = schedule(self.steps, degree)
        self.rows = deque(maxlen=degree + 2)
        self.key = self.last = None
        self.full = self.peak = self.resets = 0
        self.predicted = []

    def clear(self):
        self.rows.clear()
        self.key = self.last = None

    def diagnose(self, executor, step, latent, timesteps, context, rest, kwargs):
        """Score both forecasts against the same full raw output. Never feed a prediction back."""
        model = executor.class_obj
        capture = []
        hook = model.final_layer.register_forward_pre_hook(lambda _, inputs: capture.append(inputs[0].detach()))
        try:
            output = executor(latent, timesteps, context, *rest, **kwargs)
        finally:
            hook.remove()
        self.full += 1
        if len(capture) != 1:
            raise ValueError("ambiguous Anima head call")
        hidden = capture[0]
        size = (hidden.nbytes + output.nbytes) * self.rows.maxlen
        if size > 384 << 20:
            raise ValueError("teacher history exceeds budget")
        if len(self.rows) == self.rows.maxlen:
            indices, inputs, outputs = zip(*self.rows)
            weights = coefficients(indices, step, self.steps, self.degree)
            raw = project(outputs, weights)
            estimate = head(model, project(inputs, weights), timesteps, context, latent.shape)
            ref = output.float()
            scale = ref.norm().clamp_min(1e-9)
            scores = torch.stack([(v.float() - ref).norm() / scale for v in (raw, estimate, outputs[-1])])
            if not torch.isfinite(scores).all().item():
                raise ValueError("non-finite teacher error")
            logging.info("Blackwell teacher step=%d output=%.7f hidden=%.7f hold=%.7f", step, *scores.tolist())
        if step + 1 < self.steps:
            self.rows.append((step, hidden.clone(), output.detach().clone()))
            self.peak = max(self.peak, len(self.rows) * (hidden.nbytes + output.nbytes))
        else:
            self.rows.clear()
        return output

    def __call__(self, apply, args):
        from comfy.patcher_extension import WrappersMP, get_all_wrappers

        x, t, cond = args["input"], args["timestep"], args["c"]
        opts = cond.get("transformer_options", {})
        uuids = tuple(opts.get("uuids", ()))
        cfg = tuple(args["cond_or_uncond"])
        model = getattr(apply, "__self__", None)
        patcher = getattr(model, "current_patcher", None)
        values = t.tolist()
        step = self.index.get(values[0])
        if (step is None or not uuids or len(uuids) != len(cfg) or any(v != values[0] for v in values)
                or "control" in cond or opts.get("patches_replace") or opts.get("patches")
                or getattr(patcher, "current_hooks", None) or get_all_wrappers(WrappersMP.DIFFUSION_MODEL, opts)):
            self.clear()
            self.resets += 1
            return apply(x, t, **cond)
        key = (id(model), id(patcher), getattr(patcher, "patches_uuid", None), uuids, cfg, x.shape, x.device, x.dtype)
        if self.key is not None and (self.key != key or self.last + 1 != step):
            self.clear()
            self.resets += 1
        self.key, self.last = key, step

        def diffusion(executor, latent, timesteps, context, *rest, **kwargs):
            model = executor.class_obj
            if self.mode == "teacher":
                return self.diagnose(executor, step, latent, timesteps, context, rest, kwargs)
            if len(self.rows) == self.rows.maxlen and step in self.targets:
                indices, features = zip(*self.rows)
                coeffs = coefficients(indices, step, self.steps, self.degree)
                prediction = project(features, coeffs)
                if torch.isfinite(prediction).all().item():
                    result = prediction if self.mode == "output" else head(model, prediction, timesteps, context, latent.shape)
                    if self.mode == "output" or torch.isfinite(result).all().item():
                        self.predicted.append(step)
                        return result
                self.clear()
                self.resets += 1
            self.full += 1
            if not self.targets or step >= self.targets[-1]:
                self.rows.clear()
                return executor(latent, timesteps, context, *rest, **kwargs)
            # Attach only to the current instance for this invocation. No replacement of forward.
            capture = []
            hook = None
            if self.mode == "hidden":
                hook = model.final_layer.register_forward_pre_hook(lambda _, inputs: capture.append(inputs[0].detach()))
            try:
                output = executor(latent, timesteps, context, *rest, **kwargs)
            finally:
                if hook is not None:
                    hook.remove()
            if self.mode == "output":
                capture.append(output.detach())
            if len(capture) != 1:
                self.clear()
                self.resets += 1
                return output
            feature = capture[0]
            if self.rows and (self.rows[-1][1].shape != feature.shape or self.rows[-1][1].dtype != feature.dtype):
                self.clear()
                self.resets += 1
            if feature.nbytes * self.rows.maxlen <= 384 << 20:
                self.rows.append((step, feature.clone()))
                self.peak = max(self.peak, sum(v.nbytes for _, v in self.rows))
            return output

        wrappers = dict(opts.get("wrappers", {}))
        wrappers[WrappersMP.DIFFUSION_MODEL] = {"blackwell_spectrum": [diffusion]}
        return apply(x, t, **dict(cond, transformer_options=dict(opts, wrappers=wrappers)))


def spectrum_sampler(mode, degree):
    if mode not in ("output", "hidden", "teacher") or degree not in (6, 8):
        raise ValueError("invalid spectrum setting")

    def sample(executor, model_wrap, sigmas, extra_args, *args, **kwargs):
        options = extra_args["model_options"]
        values = sigmas.tolist()
        if (executor.class_obj.sampler_function.__name__ not in ("sample_euler", "sample_euler_ancestral")
                or len(executor.wrappers) != 1 or "model_function_wrapper" in options
                or "multigpu_thread_pool" in options or not all(a > b >= 0 for a, b in zip(values, values[1:]))
                or type(model_wrap.inner_model.diffusion_model).__name__ != "Anima"):
            return executor(model_wrap, sigmas, extra_args, *args, **kwargs)
        state = Forecast(values, mode, degree)
        local = dict(extra_args, model_options=dict(options, model_function_wrapper=state))
        try:
            return executor(model_wrap, sigmas, local, *args, **kwargs)
        finally:
            state.clear()
            logging.info("Blackwell Spectrum mode=%s degree=%d full=%d predicted=%s resets=%d bytes=%d",
                         mode, degree, state.full, ",".join(map(str, state.predicted)) or "-",
                         state.resets, state.peak)
    return sample
