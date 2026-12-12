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
