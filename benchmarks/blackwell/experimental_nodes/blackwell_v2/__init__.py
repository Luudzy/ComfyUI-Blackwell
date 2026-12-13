"""Local-only benchmark nodes, outside the normal ComfyUI search path."""
import os
import sys

from comfy.patcher_extension import WrappersMP
from comfy_api.latest import ComfyExtension, io

from .gate import scoped_sampler
from .upscale import BlackwellTrtUpscale


class BlackwellGuardedCache(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BlackwellGuardedCache",
            display_name="Blackwell Guarded Cache (E3)",
            category="blackwell/experimental",
            is_experimental=True,
            inputs=[
                io.Model.Input("model"),
                io.Float.Input("limit", default=0.20, min=0, max=1, step=0.01),
                io.Float.Input("budget", default=1.2, min=0, max=4, step=0.05),
                io.Boolean.Input("telemetry", default=False),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, limit, budget, telemetry):
        patched = model.clone()
        patched.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, "blackwell_v2", scoped_sampler(limit, budget, telemetry))
        return io.NodeOutput(patched)


class BlackwellTextKV(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="BlackwellTextKV", display_name="Anima Text KV (E3)",
                         category="blackwell/experimental", is_experimental=True,
                         inputs=[io.Model.Input("model")], outputs=[io.Model.Output()])

    @classmethod
    def execute(cls, model):
        from .conditioning_kv import scoped_kv
        patched = model.clone()
        patched.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, "blackwell_text_kv", scoped_kv)
        return io.NodeOutput(patched)


class BlackwellSamRegions(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        sam = io.Custom("SAM_MODEL")
        return io.Schema(node_id="BlackwellSamRegions", display_name="Scoped SAM regions (E3)",
                         category="blackwell/experimental", is_experimental=True,
                         inputs=[sam.Input("sam_model")], outputs=[sam.Output()])

    @classmethod
    def execute(cls, sam_model):
        from impact import core
        from .sam_regions import for_regions
        return io.NodeOutput(for_regions(sam_model, core))


class BlackwellSpectral(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="BlackwellSpectral", display_name="Anima spectral study (E3)",
                         category="blackwell/experimental", is_experimental=True,
                         inputs=[io.Model.Input("model"), io.Combo.Input("strategy", options=[
                             "hidden", "output", "hidden8", "output8", "teacher", "dct50", "dct75"])],
                         outputs=[io.Model.Output()])

    @classmethod
    def execute(cls, model, strategy):
        from .forecast import spectrum_sampler
        from .progressive import speed_sampler
        if (model.get_all_wrappers(WrappersMP.SAMPLER_SAMPLE)
                or model.get_all_wrappers(WrappersMP.DIFFUSION_MODEL)
                or "model_function_wrapper" in model.model_options):
            raise ValueError("Use a separate model branch without another sampling patch")
        if strategy.startswith("dct"):
            wrapper = speed_sampler(int(strategy[-2:]) / 100)
        else:
            wrapper = spectrum_sampler(strategy.rstrip("8"), 8 if strategy.endswith("8") else 6)
        patched = model.clone()
        patched.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, "blackwell_spectral", wrapper)
        return io.NodeOutput(patched)


class BlackwellQKVStudy(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="BlackwellQKVStudy", display_name="Anima block 0 W8A8 (E3)",
                         category="blackwell/experimental", is_experimental=True,
                         inputs=[io.Model.Input("model")], outputs=[io.Model.Output()])

    @classmethod
    def execute(cls, model):
        from comfy.ldm.cosmos.predict2 import Attention
        from .qkv_study import sampler, specialize

        if (type(model.model.diffusion_model).__name__ != "Anima" or model.object_patches
                or model.get_all_wrappers(WrappersMP.SAMPLER_SAMPLE)
                or model.get_all_wrappers(WrappersMP.DIFFUSION_MODEL)
                or "model_function_wrapper" in model.model_options):
            raise ValueError("Expected the unwrapped Anima benchmark model")
        layer = model.model.diffusion_model.blocks[0].self_attn
        if type(layer) is not Attention or not layer.is_selfattn or layer.n_heads * layer.head_dim != 2048:
            raise ValueError("Expected the V5 projection layout")
        result = model.clone()
        result.add_object_patch("diffusion_model.blocks.0.self_attn.compute_qkv", specialize(layer))
        result.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, "blackwell_qkv", sampler())
        return io.NodeOutput(result)


class BlackwellSpatialVAE(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="BlackwellSpatialVAE", display_name="Single-frame WanVAE (E3)",
                         category="blackwell/experimental", is_experimental=True,
                         inputs=[io.Vae.Input("vae")], outputs=[io.Vae.Output()])

    @classmethod
    def execute(cls, vae):
        from .spatial_vae import spatial_vae
        return io.NodeOutput(spatial_vae(vae))


class BenchmarkExtension(ComfyExtension):
    async def get_node_list(self):
        result = [BlackwellGuardedCache, BlackwellTrtUpscale, BlackwellSamRegions, BlackwellSpectral,
                  BlackwellQKVStudy, BlackwellSpatialVAE]
        if os.environ.get("BLACKWELL_KV_PROBE") == "64":
            from comfy.ldm.cosmos.predict2 import Attention
            from .conditioning_kv import with_kv

            Attention.compute_qkv = with_kv(Attention.compute_qkv)
            result.append(BlackwellTextKV)
        return result


async def comfy_entrypoint():
    if os.environ.get("BLACKWELL_PNG_PROBE") == "4":
        from nodes import NODE_CLASS_MAPPINGS
        from png_stripes import benchmark_encoder

        images = sys.modules[NODE_CLASS_MAPPINGS["SaveImageAdvanced"].__module__]
        images._encode_image = benchmark_encoder(images)
    if os.environ.get("BLACKWELL_BLEND_PROBE") == "1":
        from rrdb_blend import install
        install()
    return BenchmarkExtension()
