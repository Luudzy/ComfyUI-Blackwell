from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

B = Path(__file__).resolve().parents[2] / "benchmarks/blackwell"
sys.path[:0] = [str(B), str(B / "experimental_nodes/blackwell_v2")]
from forecast import Forecast, coefficients, schedule, spectrum_sampler  # noqa: E402
from progressive import Bands, transition  # noqa: E402
from paired_v2 import workflow  # noqa: E402
from spectral_profiles import PROFILES, dispatch  # noqa: E402


def test_weights_and_schedule():
    assert list(schedule(20, 6)) == [8, 10, 12, 14]
    assert list(schedule(16, 6)) == [8, 10]
    assert list(schedule(10, 6)) == []
    assert list(schedule(20, 8)) == [10, 12, 14]
    steps = [0, 1, 2, 3, 4, 5, 6, 7]
    weights = coefficients(steps, 8, 20, 6)
    basis = np.cos(np.outer(np.arccos(np.arange(9) / 10 - 1), np.arange(7)))
    expected = np.linalg.lstsq(np.vstack([basis[:-1], np.sqrt(0.5) * np.eye(7)]),
                               np.concatenate([steps, np.zeros(7)]), rcond=None)[0]
    assert np.dot(weights, steps) == pytest.approx(0.75 * 8 + 0.25 * basis[-1] @ expected)
    with pytest.raises(ValueError):
        coefficients(steps + [7], 8, 20, 6)


class Final(torch.nn.Module):
    def forward(self, x, embedding, adaln_lora_B_T_3D=None):
        return x + embedding.item() ** 2


class FakeModel:
    def __init__(self):
        self.current_patcher = SimpleNamespace(patches_uuid=1)
        self.final_layer = Final()
        self.t_embedder = [lambda t: t, lambda t: (t, None)]
        self.t_embedding_norm = self.unpatchify = lambda x: x
        self.calls = 0
        self.class_obj = self

    def apply_model(self, x, t, transformer_options):
        call = transformer_options["wrappers"]["diffusion_model"]["blackwell_spectrum"][0]
        return call(self, x, t, x)

    def __call__(self, x, t, context):
        self.calls += 1
        return self.final_layer(x, t)


def args_for(i):
    return {"input": torch.ones((1, 1, 1, 2, 2)), "timestep": torch.tensor([20. - i]), "cond_or_uncond": [0],
            "c": {"transformer_options": {"uuids": ["positive"]}}}


def test_current_head_and_no_hook_leak():
    results = []
    for mode in ("hidden", "output"):
        model = FakeModel()
        forecast = Forecast(list(range(20, -1, -1)), mode)
        answers = [forecast(model.apply_model, args_for(i)) for i in range(20)]
        assert model.calls == forecast.full == 16
        assert forecast.predicted == [8, 10, 12, 14] and not forecast.rows
        assert not model.final_layer._forward_pre_hooks
        assert answers[-1].eq(2).all()
        results.append(answers[8])
    expected = 12 ** 2 + sum(coefficients(list(range(8)), 8, 20, 6))
    assert results[0].flatten()[0].item() == pytest.approx(expected)
    assert not torch.equal(*results)


@pytest.mark.parametrize("change", ["lora", "branch", "timestep", "conditioning"])
def test_invalidate(change):
    model = FakeModel()
    state = Forecast(list(range(20, -1, -1)), "hidden")
    for i in range(8):
        state(model.apply_model, args_for(i))
    args = args_for(8)
    if change == "lora":
        model.current_patcher.patches_uuid = 2
    elif change == "branch":
        args["cond_or_uncond"] = [1]
    elif change == "conditioning":
        args["c"]["transformer_options"]["uuids"] = ["other"]
    else:
        args["timestep"] = torch.tensor([13.0])
    state(model.apply_model, args)
    assert not state.predicted and state.resets == 1 and len(state.rows) == 1


@pytest.mark.parametrize("scale", [0.5, 0.75])
def test_dct_reconstruction_and_noise(scale):
    x = torch.randn(4, 16, 1, 152, 104, generator=torch.Generator().manual_seed(42))
    b = Bands(x.shape, scale, "cpu")
    low = b.shrink(x)
    assert low.shape[-2:] == (int(152 * scale), int(104 * scale))
    assert low.std().item() == pytest.approx(1, abs=0.01)
    recovered, sigma = b.expand(low, x, 1)
    assert sigma == 1
    torch.testing.assert_close(x, recovered, atol=1e-6, rtol=1e-6)
    t = 0.7
    full, aligned = b.expand(low * t, x, t)
    assert t < aligned < 1
    torch.testing.assert_close(full, x * aligned, atol=2e-6, rtol=2e-6)
    assert transition([1 - j/20 for j in range(21)]) == 6
    assert transition([0.9, 0.5, 0.0]) is None


def test_workflows_and_trace_checks():
    base = workflow(B / "v5-reference.json", "PNG1", steps=(20, 16, 10))
    for profile in PROFILES:
        g = workflow(B / "v5-reference.json", profile, steps=(20, 16, 10))
        if profile == "VAE2D":
            source = g.pop("spatial")["inputs"]["vae"]
            for nid in ("7", "24", "44"):
                assert g[nid]["inputs"]["vae"] == ["spatial", 0]
                g[nid]["inputs"]["vae"] = source
            assert g == base
            continue
        assert g["2"]["inputs"]["model"] == ["v4-k", 0]
        g["2"]["inputs"]["model"] = g.pop("v4-k")["inputs"]["model"]
        assert g == base
    log = "Blackwell Spectrum mode=hidden degree=6 full=16 predicted=8,10,12,14 resets=0 bytes=262144"
    assert dispatch(log, base, "SPEC_HEAD")["full"] == 16
    for bad in ("", log * 2, log.replace("14", "18"), log.replace("resets=0", "resets=1")):
        with pytest.raises(ValueError):
            dispatch(bad, base, "SPEC_HEAD")
    dct = "Blackwell DCT scale=0.75 low=8 full=12 sigma=0.702 aligned=0.758 evaluations=20/20"
    assert dispatch(dct, base, "SPEED75")["low"] == 8
    with pytest.raises(ValueError):
        dispatch(dct, base, "SPEED50")
    with pytest.raises(ValueError):
        spectrum_sampler("linear", 6)

@pytest.mark.parametrize("kernel,groups,stride", [(1, 1, 1), (3, 2, 1), (3, 1, 2)])
def test_single_frame_causal_slice(kernel, groups, stride):
    from spatial_vae import specialize

    layer = torch.nn.Conv3d(4, 8, kernel, padding=(0, kernel // 2, kernel // 2),
                            stride=(1, stride, stride), groups=groups)
    original = layer._conv_forward
    layer._conv_forward = lambda a, b, c, mode: original(a, b, c)
    fn = specialize(layer, "test")
    x = torch.randn(1, 4, 1, 15, 11)
    padded = torch.nn.functional.pad(x, (0, 0, 0, 0, kernel - 1, 0))
    expected = original(padded, layer.weight, layer.bias)
    torch.testing.assert_close(fn(x, layer.weight, layer.bias, "causal_zero"), expected)
    torch.testing.assert_close(fn(padded, layer.weight, layer.bias), expected, rtol=0, atol=0)


def test_packed_projection_lifetime():
    from qkv_study import State, sampler, _ACTIVE

    patcher = SimpleNamespace(patches_uuid=1)
    model = SimpleNamespace(current_patcher=patcher)
    layer = object()
    x = torch.randn(1, 8, 4)

    def pack(_, x):
        return (x.clone(),)

    state = State(model, False)
    first = state.resolve(layer, x, pack)
    assert state.resolve(layer, x, pack) is first and state.packs == 1
    patcher.patches_uuid = 2
    assert state.resolve(layer, x, pack) is not first and state.packs == 2
    assert state.resolve(layer, x.half(), pack)[0].dtype == torch.float16
    patcher.current_hooks = {"active"}
    assert state.resolve(layer, x, pack) is None and state.packed is None
    patcher.current_hooks = None
    seen = []

    class Failing:
        wrappers = (1,)

        def __call__(self, *args):
            active = _ACTIVE.get()
            seen.append(active)
            active.resolve(layer, x, pack)
            raise ValueError("interrupted")

    wrapper = sampler()
    for _ in range(2):
        with pytest.raises(ValueError, match="interrupted"):
            wrapper(Failing(), SimpleNamespace(inner_model=model), None, {"model_options": {}})
        assert _ACTIVE.get() is None and seen[-1].packed is None
    assert seen[0] is not seen[1]


def test_projection_reuses_original_postprocessing():
    from qkv_study import split_and_normalize

    class Layer:
        n_heads, head_dim = 2, 3
        q_norm, k_norm, v_norm = torch.nn.Identity(), torch.nn.Identity(), torch.nn.Identity()

        def compute_qkv(self, x, context, rope, opts):
            assert context is None and self.is_selfattn and opts["ok"]
            return self.q_norm(self.q_proj(x)) + rope, self.k_norm(self.k_proj(x)), self.v_norm(self.v_proj(x))

    layer = Layer()
    x = torch.randn(1, 5, 6)
    ref = (x + 4, x - 3, -x)
    qkv = torch.cat([x, ref[1], ref[2]], dim=-1)
    torch.testing.assert_close(split_and_normalize(layer.compute_qkv, layer, x, qkv, 4, {"ok": True}), ref)
    base = workflow(B / "v5-reference.json", "PNG1", steps=(20, 16, 10))
    log = "Blackwell W8 calls=20 packs=1 bypass=0 bytes=12582912"
    assert dispatch(log, base, "W8QKV")["full"] == 20
    for bad in (log * 2, log.replace("bypass=0", "bypass=1"), log.replace("packs=1", "packs=2")):
        with pytest.raises(ValueError):
            dispatch(bad, base, "W8QKV")


def test_w8_profiler_dispatch():
    from spectral_profiles import verify_w8_trace

    line = "Blackwell W8 trace rows=7904 events=2 quant=1 cutlass_i8=1 l2=0.0097290"
    assert verify_w8_trace(line, True)["cutlass_i8"] == 1
    assert verify_w8_trace("", False) is None
    for log, cold in [(line, False), ("", True), (line.replace("cutlass_i8=1", "cutlass_i8=0"), True)]:
        with pytest.raises(ValueError):
            verify_w8_trace(log, cold)


def test_schedule_review_only_allows_step_changes():
    from copy import deepcopy
    from sampling_review import verify_graph

    reference = workflow(B / "v5-reference.json", "BALANCED")
    alternate = workflow(B / "v5-reference.json", "BALANCED", steps=(16, 12, 8))
    verify_graph(reference, deepcopy(alternate))
    for node, key, value in (("2", "steps", 14), ("2", "cfg", 1), ("44", "denoise", 0.3),
                             ("24", "bbox_threshold", 0.2), ("40", "format.compression_level", 9)):
        modified = deepcopy(alternate)
        modified[node]["inputs"][key] = value
        with pytest.raises(ValueError):
            verify_graph(reference, modified)


def test_teacher_returns_full_trajectory_and_scores_tail(caplog):
    import logging

    model = FakeModel()
    state = Forecast(list(range(20, -1, -1)), "teacher")
    with caplog.at_level(logging.INFO):
        for i in range(20):
            actual = state(model.apply_model, args_for(i))
            assert actual.eq(1 + (20 - i) ** 2).all()
    assert not state.rows and not state.predicted and state.full == model.calls == 20
    assert not model.final_layer._forward_pre_hooks
    section = caplog.text + "Blackwell Spectrum mode=teacher degree=6 full=20 predicted=- resets=0 bytes=256"
    graph = workflow(B / "v5-reference.json", "SPEC_TRACE", steps=(20, 16, 10))
    rows = dispatch(section, graph, "SPEC_TRACE")["relative_l2"]
    assert len(rows) == 12 and rows[-1]["step"] == 19
    assert rows[0]["hold"] == pytest.approx((13**2 - 12**2) / (1 + 12**2), abs=1e-6)
    with pytest.raises(ValueError):
        dispatch(section.replace("teacher step=19", "teacher step=18"), graph, "SPEC_TRACE")
