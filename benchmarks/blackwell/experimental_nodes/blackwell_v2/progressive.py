"""Single-transition DCT sampler for isolated, unmasked Anima text-to-image runs."""
import logging
import math

import torch


def lowpass(size, small, device):
    """Rows of the restriction are orthonormal. Transpose is the corresponding expansion."""
    def basis(n):
        angles = (torch.arange(n, dtype=torch.float64) + 0.5) * (math.pi / n)
        mat = torch.cos(torch.arange(small, dtype=torch.float64)[:, None] * angles)
        mat[0] *= 2 ** -0.5
        return mat * math.sqrt(2 / n)

    return (basis(small).T @ basis(size)).to(device=device, dtype=torch.float32)


class Bands:
    def __init__(self, shape, scale, device):
        h, w = shape[-2:]
        y, x = round(h * scale), round(w * scale)
        if not (0 < y < h and 0 < x < w and y % 2 == x % 2 == 0 and h * x == w * y):
            raise ValueError("unaligned DCT shape")
        self.h = lowpass(h, y, device)
        self.w = lowpass(w, x, device)
        self.ratio = h / y

    def shrink(self, latent):
        return (self.h @ latent.float() @ self.w.T).to(latent.dtype)

    def lift(self, latent):
        return self.h.T @ latent.float() @ self.w

    def expand(self, latent, initial, sigma):
        # Recover the untouched, independent high-frequency part of the original Gaussian.
        high = initial.float() - self.lift(self.shrink(initial))
        gain = self.ratio / (1 + sigma * (self.ratio - 1))
        return ((self.lift(latent) + sigma * high) * gain).to(latent.dtype), sigma * gain


def transition(sigmas):
    if (len(sigmas) < 9 or sigmas[0] != 1 or sigmas[-1] != 0
            or not all(a > b for a, b in zip(sigmas, sigmas[1:]))):
        return None
    # Keep at least the last half at the target resolution.
    return min(range(1, (len(sigmas) - 1) // 2 + 1), key=lambda j: abs(sigmas[j] - 0.7))


def progressive(base, scale):
    def run(model, x, sigmas, extra_args, callback=None, disable=None):
        from comfy.k_diffusion.sampling import default_noise_sampler

        values = sigmas.tolist()
        split = transition(values)
        if split is None or scale == 1 or x.shape[-2:] != (152, 104):
            return base(model, x, sigmas, extra_args=extra_args, callback=callback, disable=disable)
        bands = Bands(x.shape, scale, x.device)
        small = bands.shrink(x)
        noise = default_noise_sampler(x, seed=extra_args["seed"])
        calls = 0

        def step(info):
            nonlocal calls
            if callback is not None:
                callback(dict(info, i=calls))
            calls += 1

        def small_noise(a, b):
            return bands.shrink(noise(a, b))

        z = base(model, small, sigmas[:split + 1], extra_args=extra_args,
                 callback=step, disable=True, noise_sampler=small_noise)
        full, adjusted = bands.expand(z, x, values[split])
        remaining = sigmas[split:].clone()
        remaining[0] = adjusted
        out = base(model, full, remaining, extra_args=extra_args, callback=step, disable=True, noise_sampler=noise)
        if calls != len(values) - 1 or out.shape != x.shape:
            raise RuntimeError("incomplete progressive sampling")
        logging.info("Blackwell DCT scale=%.2f low=%d full=%d sigma=%.6f aligned=%.6f evaluations=%d/%d",
                     scale, split, calls - split, values[split], adjusted, calls, len(values) - 1)
        return out
    return run


def speed_sampler(scale):
    if scale not in (0.5, 0.75, 1.0):
        raise ValueError("invalid scale")

    def sample(executor, model_wrap, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar):
        from comfy.k_diffusion.sampling import sample_euler_ancestral
        from comfy.model_sampling import CONST
        from comfy.samplers import KSAMPLER

        sampler = executor.class_obj
        model = model_wrap.inner_model
        options = extra_args["model_options"]
        args = model_wrap, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar
        if (scale == 1 or sampler.sampler_function is not sample_euler_ancestral or sampler.extra_options
                or sampler.inpaint_options or denoise_mask is not None or len(executor.wrappers) != 1
                or type(model.diffusion_model).__name__ != "Anima" or not isinstance(model.model_sampling, CONST)
                or getattr(model.model_sampling, "noise_scale", 1.0) != 1.0 or extra_args.get("seed") is None
                or "model_function_wrapper" in options or "multigpu_thread_pool" in options
                or noise.ndim not in (4, 5) or (noise.ndim == 5 and noise.shape[2] != 1)):
            return executor(*args)
        # Call the original KSAMPLER class with a local sampler function. No registry mutation.
        local = KSAMPLER(progressive(sample_euler_ancestral, scale))
        return local.sample(*args)
    return sample
