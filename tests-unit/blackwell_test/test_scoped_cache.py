from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/blackwell/experimental_nodes/blackwell_v2"))
from gate import scoped_sampler  # noqa: E402


def simulate(edit=None, limit=0.1, budget=0.5, wrapper=None):
    calls = []
    options = {}
    timeline = torch.arange(10.0, -1.0, -1.0)

    def executor(model, sigmas, extra):
        gate = extra["model_options"]["model_function_wrapper"]
        for i, t in enumerate(sigmas[:-1]):
            args = {"input": torch.full((2, 1, 2, 2), 1.0 + 0.01 * i), "timestep": t.repeat(2),
                    "cond_or_uncond": [0, 1], "c": {"transformer_options": {"uuids": ["a", "b"]}}}
            if edit:
                edit(i, args)

            def apply(x, timestep, **cond):
                calls.append(i)
                return x + 1

            gate(apply, args)
        return gate

    gate = (wrapper or scoped_sampler(limit, budget, False))(executor, None, timeline, {"model_options": options})
    assert gate.last is None
    assert not options
    return calls


def test_isolation_protection_and_budget():
    wrapper = scoped_sampler(0.1, 0.5, False)
    assert simulate(wrapper=wrapper) == simulate(wrapper=wrapper) == [0, 1, 3, 5, 7, 8, 9]
    assert simulate(budget=0.005) == list(range(10))


@pytest.mark.parametrize("field", ["uuids", "branch", "control", "shape", "spike", "nan", "time"])
def test_fallback_on_change(field):
    def edit(i, args):
        if i != 2:
            return
        if field == "uuids":
            args["c"]["transformer_options"]["uuids"][0] = "new"
        elif field == "branch":
            args["cond_or_uncond"].reverse()
        elif field == "control":
            args["c"]["control"] = True
        elif field == "shape":
            args["input"] = torch.ones(2, 1, 8, 8)
        elif field == "time":
            args["timestep"][1] += 1
        else:
            args["input"][1] = 10 if field == "spike" else float("nan")

    assert 2 in simulate(edit)


def test_existing_wrapper_is_preserved():
    args = {"model_options": {"model_function_wrapper": object()}}
    assert scoped_sampler(1, 1, False)(lambda m, s, a: a, None, torch.tensor([1, 0]), args) is args

@pytest.mark.parametrize("change", ["model", "patches", "hooks"])
def test_changed_model_forces_evaluation(change):
    from types import SimpleNamespace
    from gate import Window

    class Model:
        def __init__(self):
            self.current_patcher = SimpleNamespace(patches_uuid="first", current_hooks=None)

        def apply(self, x, timestep, **cond):
            return x + 1

    model = Model()
    gate = Window(list(range(10, -1, -1)), 1, 2)
    for i in range(3):
        if i == 2:
            if change == "model":
                model = Model()
            elif change == "patches":
                model.current_patcher.patches_uuid = "next"
            else:
                model.current_patcher.current_hooks = object()
        gate(model.apply, {"input": torch.ones(1, 2), "timestep": torch.tensor([10 - i]),
                           "cond_or_uncond": [0], "c": {"transformer_options": {"uuids": ["a"]}}})
    assert gate.computed == 3 and gate.skipped == 0


def test_cleanup_after_interrupted_sampler():
    seen = []

    def interrupted(model, sigmas, extra):
        gate = extra["model_options"]["model_function_wrapper"]
        seen.append(gate)
        gate.last = torch.ones(1)
        raise InterruptedError

    with pytest.raises(InterruptedError):
        scoped_sampler(1, 1, False)(interrupted, None, torch.arange(10, -1, -1), {"model_options": {}})
    assert seen[0].last is None


@pytest.mark.parametrize("sigmas", [[5, 4, 4, 2, 1], [5, 4, 6, 1, 0], [5, 3, 1, -1]])
def test_invalid_schedule_bypasses_cache(sigmas):
    original = {"model_options": {}}
    assert scoped_sampler(1, 1, False)(lambda m, s, a: a, None, torch.tensor(sigmas), original) is original


def test_legacy_node_uses_per_sample_wrappers(caplog):
    from copy import deepcopy

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/blackwell"))
    from predictive_cache_node import PredictiveStepCache

    class FakePatcher:
        def __init__(self):
            self.wrappers = {"other": 42}

        def clone(self):
            return deepcopy(self)

        def add_wrapper_with_key(self, hook, key, func):
            self.wrappers[key] = func

        def remove_wrappers_with_key(self, hook, key):
            self.wrappers.pop(key, None)

    node = PredictiveStepCache()
    original = FakePatcher()
    assert node.apply(original, 0.2, "linear", 0.4, 1.8) == (original,)
    assert "without this cache" in caplog.text
    assert node.apply(original, 0.0, "hold", 1.0, 1.0) == (original,)
    guarded, = node.apply(original, 0.2, "guarded", 0, 0)
    assert original.wrappers == {"other": 42} and guarded.wrappers["other"] == 42
    wrapper = guarded.wrappers["blackwell_pcache"]
    assert simulate(wrapper=wrapper) == simulate(wrapper=wrapper) == [0, 1, 3, 5, 7, 8, 9]
    hold, = node.apply(guarded, 0.2, "hold", 0, 0)
    calls = simulate(wrapper=hold.wrappers["blackwell_pcache"])
    assert 2 in calls and 3 in calls and 4 not in calls
