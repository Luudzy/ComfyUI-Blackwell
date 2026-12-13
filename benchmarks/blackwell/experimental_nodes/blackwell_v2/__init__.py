"""Local-only benchmark nodes, outside the normal ComfyUI search path."""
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


class BenchmarkExtension(ComfyExtension):
    async def get_node_list(self):
        return [BlackwellGuardedCache, BlackwellTrtUpscale]


async def comfy_entrypoint():
    return BenchmarkExtension()
