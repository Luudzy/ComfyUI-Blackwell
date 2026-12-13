"""E3 experiment. Limit reuse to one evaluation, with adaptive rejection on observed output drift."""
import logging
import math

import torch


def drift(a, b):
    # Bound each CFG branch separately, even when Comfy batches both branches.
    delta = (a - b).float().flatten(1).abs().mean(1)
    scale = b.float().flatten(1).abs().mean(1).clamp_min(1e-6)
    return (delta / scale).amax()


class Window:
    def __init__(self, sigmas, limit, budget, factors=None):
        self.index = {s: i for i, s in enumerate(sigmas[:-1])}
        self.start = max(2, len(self.index) // 5)
        self.stop = len(self.index) - 2
        self.limits = [limit] * len(self.index)
        if factors is not None:
            early, late = factors
            for i in range(len(self.index)):
                pct = i / len(self.index)
                self.limits[i] *= early if pct < 0.35 else late if pct > 0.70 else 1
        self.budget = budget
        self.last = None
        self.skipped = self.computed = self.rejected = 0
        self.error = 0.0

    def __call__(self, apply, args):
        x, t, cond = args["input"], args["timestep"], args["c"]
        opts = cond.get("transformer_options", {})
        uuids = tuple(opts.get("uuids", ()))
        branches = tuple(args.get("cond_or_uncond", ()))
        model = getattr(apply, "__self__", None)
        patcher = getattr(model, "current_patcher", None)
        # The batch is small. Read all sigmas once instead of two blocking scalar reads.
        values = t.tolist()
        step = self.index.get(values[0])
        if (step is None or not uuids or len(uuids) != len(branches) or "control" in cond
                or opts.get("patches_replace") or opts.get("patches") or getattr(patcher, "current_hooks", None)
                or any(v != values[0] for v in values[1:])):
            self.last = None
            self.computed += 1
            return apply(x, t, **cond)
        key = (id(model), id(patcher), getattr(patcher, "patches_uuid", None),
               uuids, branches, x.shape, x.device, x.dtype)
        prev = self.last
        coherent = prev is not None and key == prev[0] and step == prev[1] + 1
        if coherent and self.start <= step < self.stop and prev[4] is not None:
            # Last observed denoised-output drift and current input movement must both be small.
            cost = float(torch.maximum(drift(x, prev[2]), prev[4]))
            if math.isfinite(cost) and cost <= self.limits[step] and self.error + cost <= self.budget:
                self.skipped += 1
                self.error += cost
                self.last = (key, step, prev[2], prev[3], None)
                return prev[3].clone()
            self.rejected += 1
        output = apply(x, t, **cond)
        self.computed += 1
        change = drift(output, prev[3]) if coherent else None
        self.last = (key, step, x, output, change)
        return output


def scoped_sampler(limit, budget, telemetry, *, factors=None):
    def sample(executor, model_wrap, sigmas, extra_args, *args, **kwargs):
        options = extra_args["model_options"]
        schedule = sigmas.tolist()
        if (limit <= 0 or budget <= 0 or "model_function_wrapper" in options or "multigpu_thread_pool" in options
                or not all(s > t >= 0 for s, t in zip(schedule, schedule[1:]))):
            return executor(model_wrap, sigmas, extra_args, *args, **kwargs)
        gate = Window(schedule, limit, budget, factors)
        local = dict(extra_args, model_options=dict(options, model_function_wrapper=gate))
        try:
            return executor(model_wrap, sigmas, local, *args, **kwargs)
        finally:
            gate.last = None
            if telemetry:
                logging.info("Blackwell V2 steps=%d full=%d reused=%d rejected=%d accumulated=%.5f",
                             len(schedule) - 1, gate.computed, gate.skipped, gate.rejected, gate.error)
    return sample
