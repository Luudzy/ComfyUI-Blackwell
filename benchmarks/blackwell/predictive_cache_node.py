"""Opt-in E3 sampler cache. Old linear graphs use full evaluations after the failed quality gate."""
import logging

from comfy.patcher_extension import WrappersMP
from experimental_nodes.blackwell_v2.gate import scoped_sampler


class PredictiveStepCache:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "threshold": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 2.0, "step": 0.01}),
            "mode": (["hold", "linear", "guarded"],),
            "early_factor": ("FLOAT", {"default": 0.4}),
            "late_factor": ("FLOAT", {"default": 1.8}),
        }, "optional": {
            "budget": ("FLOAT", {"default": 1.2, "min": 0.0, "max": 4.0, "step": 0.05}),
            "telemetry": ("BOOLEAN", {"default": False}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "blackwell/experimental"

    def apply(self, model, threshold, mode, early_factor, late_factor, budget=1.2, telemetry=False):
        if mode == "linear":
            logging.warning("BlackwellPredictiveStepCache linear failed visual validation. Sampling without this cache.")
            return (model,)
        if mode not in ("hold", "guarded"):
            raise ValueError("unknown predictive cache mode")
        if threshold <= 0 or budget <= 0:
            return (model,)
        # Preserve hold's early/late controls. Guarded uses one fixed bound throughout the eligible window.
        factors = (early_factor, late_factor) if mode == "hold" else None
        patched = model.clone()
        hook = WrappersMP.SAMPLER_SAMPLE
        patched.remove_wrappers_with_key(hook, "blackwell_pcache")
        patched.add_wrapper_with_key(hook, "blackwell_pcache", scoped_sampler(threshold, budget, telemetry, factors=factors))
        return (patched,)


NODE_CLASS_MAPPINGS = {"BlackwellPredictiveStepCache": PredictiveStepCache}
