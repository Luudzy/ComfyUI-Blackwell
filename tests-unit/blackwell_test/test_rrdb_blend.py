import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

B = Path(__file__).resolve().parents[2] / "benchmarks" / "blackwell"
sys.path.insert(0, str(B))
from paired_v2 import workflow  # noqa: E402
from rrdb_blend import build, compose, wrap_scale  # noqa: E402


def test_identical_postprocessing_graph():
    base = workflow(B / "v5-reference.json", "PNG1")
    for profile in ("PNG4", "BLEND"):
        assert workflow(B / "v5-reference.json", profile) == base


def test_unsupported_scale_calls_original_only():
    def upscale_tile(part):
        raise AssertionError("unexpected model execution")

    original = object()
    wrapper = wrap_scale(None, lambda *a, **kw: original)
    sample = torch.empty((1, 3, 1216, 832), device="meta")
    assert wrapper(sample, upscale_tile, 512, 512, 31) is original
    assert wrapper(sample, upscale_tile, 256, 256, 32) is original
    assert wrapper(sample, upscale_tile, 512, 512, 32, output_device="cuda") is original
    assert wrapper(sample, upscale_tile, 512, 512, 32, upscale_amount=2) is original
    assert wrapper(sample, lambda t: t, 512, 512, 32) is original


@pytest.mark.parametrize("shape", [(1, 3, 2048, 2047), (1, 4, 2048, 2048), (1, 3, 1, 1)])
def test_wrong_shape_fails_before_native_call(shape):
    with pytest.raises(ValueError):
        compose(None, [torch.empty(shape, device="meta")])


@pytest.mark.skipif(os.environ.get("BLACKWELL_TEST_BLEND") != "1", reason="Requires Windows clang++ and full size CPU buffers")
@torch.inference_mode()
def test_cpp_blend_at_all_intersections(tmp_path):
    import comfy.utils

    kernel, _ = build(tmp_path)
    sample = torch.rand((1, 3, 1216, 832), generator=torch.Generator().manual_seed(9))
    updates = []

    def upscale_tile(part):
        # Local coordinates change the actual contributions in the overlap.
        expanded = part.repeat_interleave(4, 2).repeat_interleave(4, 3)
        expanded[:, :, :128, :] = 1
        expanded[:, :, :, :128] = 0
        return expanded.contiguous(memory_format=torch.channels_last)

    expected = comfy.utils.tiled_scale(sample, upscale_tile, 512, 512, 32)
    wrapped = wrap_scale(kernel, comfy.utils.tiled_scale)
    actual = wrapped(sample, upscale_tile, 512, 512, 32, pbar=SimpleNamespace(update=updates.append))
    assert updates == [1] * 6
    assert torch.equal(expected.view(torch.int32), actual.view(torch.int32))
