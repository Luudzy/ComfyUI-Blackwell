from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

B = Path(__file__).resolve().parents[2] / "benchmarks/blackwell"
sys.path.insert(0, str(B))
sys.path.insert(0, str(B / "experimental_nodes/blackwell_v2"))
from conditioning_kv import SamplerKV, scoped_kv, with_kv  # noqa: E402
from paired_report import remove_kv, verify_kv  # noqa: E402
from paired_v2 import workflow  # noqa: E402


class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.is_selfattn = False
        self.n_heads, self.head_dim = 2, 2
        self.q_proj = self.q_norm = torch.nn.Identity()
        self.calls = 0

    @with_kv
    def project(self, x, context, rope, opts):
        self.calls += 1
        return x.unflatten(-1, (2, 2)), context * 2, context * 3


class Anima:
    def __init__(self):
        self.layer = Attention().eval()
        self.current_patcher = SimpleNamespace(current_hooks=None, patches_uuid=1)
        self.args = dict(input=torch.randn(2, 3, 4), timestep=torch.tensor([5, 5]), cond_or_uncond=[0, 1],
                         c={"context": torch.randn(2, 5, 4), "transformer_options": {"uuids": ["p", "n"]}})

    def apply(self, x, t, context, transformer_options, **other):
        return self.layer.project(x, context, None, transformer_options)


@torch.inference_mode()
@pytest.mark.parametrize("change", ["context", "weights", "cfg", "ids", "patch", "control", "hook", "self", "train"])
def test_text_cache_compares_context_and_patcher(change):
    cache, model = SamplerKV(1024), Anima()
    args = model.args
    _, k, v = cache(model.apply, args)
    k.zero_()
    v.zero_()
    args["input"].add_(1.0)
    args["c"]["context"] = args["c"]["context"].clone()
    q, k, v = cache(model.apply, args)
    assert model.layer.calls == 1 and cache.hits == 1
    assert torch.equal(q.flatten(-2), args["input"])
    assert torch.equal(k, args["c"]["context"] * 2)
    assert torch.equal(v, args["c"]["context"] * 3)
    assert "blackwell_kv" not in args["c"]["transformer_options"]
    if change == "context":
        args["c"]["context"][0, 0, 0] += 1
    elif change == "weights":
        model.current_patcher.patches_uuid += 1
    elif change == "cfg":
        args["cond_or_uncond"].reverse()
    elif change == "ids":
        args["c"]["transformer_options"]["uuids"].reverse()
    elif change == "patch":
        args["c"]["transformer_options"]["patches"] = {"attn2_patch": [True]}
    elif change == "control":
        args["c"]["control"] = True
    elif change == "hook":
        model.current_patcher.current_hooks = object()
    elif change == "self":
        model.layer.is_selfattn = True
    elif change == "train":
        model.layer.train()
    cache(model.apply, args)
    assert model.layer.calls == 2


@torch.inference_mode()
def test_capacity_and_cancellation():
    model = Anima()
    for size in (0, 180, 450):
        state = SamplerKV(size)
        for _ in range(2):
            state(model.apply, model.args)
        assert state.hits == 0 and state.peak <= size and not state.pairs
    seen = []

    def execute(m, sigmas, args):
        cache = args["model_options"]["model_function_wrapper"]
        cache(m.apply, m.args)
        seen.append(cache)
        assert cache.pairs and cache.hits == 0
        raise InterruptedError

    for seed in (123, 124):
        with pytest.raises(InterruptedError):
            scoped_kv(execute, model, None, {"model_options": {}, "seed": seed})
    assert all(c.snapshot is None and c.frame is None and not c.pairs for c in seen)
    assert seen[0] is not seen[1]


def test_integration_and_dispatch_gate():
    graph = workflow(B / "v5-reference.json", "KV64")
    remove_kv(graph)
    assert graph == workflow(B / "v5-reference.json", "PNG1")
    line = "Blackwell KV hits=3 misses=2 bypass=0 peak_bytes=512"
    assert verify_kv(line)["hits"] == 3
    for bad in ("", line * 2, line.replace("=512", "=67108865"), line.replace("=0", "=1"), line.replace("=3", "=0")):
        with pytest.raises(ValueError):
            verify_kv(bad)
