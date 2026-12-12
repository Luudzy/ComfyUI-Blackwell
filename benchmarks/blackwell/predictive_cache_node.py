"""Experimental step cache for the Anima sampler (E3). Skips model evaluations when the sampler input barely moved and returns
either the last computed output ("hold") or a linear extrapolation of the last two computed outputs over the timestep ("linear").
"hold" is the baseline behaviour of the existing step caches; "linear" is the first-order prediction hypothesis.
Install locally: custom_nodes/blackwell_pcache/__init__.py containing
    import sys; sys.path.insert(0, "<repo>/benchmarks/blackwell"); from predictive_cache_node import NODE_CLASS_MAPPINGS
State lives in the wrapper closure of one patched model and is reset whenever the timestep goes up or the shape changes.
"""
import torch


class _Stream:
    def __init__(self):
        self.reset()

    def reset(self):
        self.prev_x = None
        self.outs = []  # up to two (timestep, output) pairs of computed steps
        self.acc = 0.0
        self.skips = 0
        self.computes = 0


def _threshold(pct, base, early, late):
    return base * early if pct < 0.35 else base * late if pct > 0.70 else base


class PredictiveStepCache:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "threshold": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 2.0, "step": 0.01}),
                             "mode": (["hold", "linear"],), "early_factor": ("FLOAT", {"default": 0.4}), "late_factor": ("FLOAT", {"default": 1.8})}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "blackwell/experimental"

    def apply(self, model, threshold, mode, early_factor, late_factor):
        m = model.clone()
        streams = {0: _Stream(), 1: _Stream()}

        def wrapper(apply_model, args):
            x, t = args["input"], args["timestep"]
            st = streams[1 if 1 in args.get("cond_or_uncond", [0]) else 0]
            t_val = float(t[0])
            if st.prev_x is not None and (x.shape != st.prev_x.shape or (st.outs and t_val > st.outs[-1][0] + 1e-4)):
                st.reset()
            pct = max(0.0, min(1.0, 1.0 - t_val / 1000.0))
            if st.prev_x is not None:
                st.acc += ((st.prev_x - x).abs().mean() / st.prev_x.abs().mean().clamp(min=1e-8)).float().item()
                if st.acc < _threshold(pct, threshold, early_factor, late_factor):
                    st.skips += 1
                    t1, o1 = st.outs[-1]
                    if mode == "linear" and len(st.outs) == 2:
                        t0, o0 = st.outs[0]
                        return o1 + (o1 - o0) * ((t_val - t1) / (t1 - t0))
                    return o1
            st.acc = 0.0
            out = apply_model(x, t, **args["c"])
            st.prev_x = x
            st.outs = (st.outs + [(t_val, out)])[-2:]
            st.computes += 1
            return out

        m.set_model_unet_function_wrapper(wrapper)
        return (m,)


NODE_CLASS_MAPPINGS = {"BlackwellPredictiveStepCache": PredictiveStepCache}
