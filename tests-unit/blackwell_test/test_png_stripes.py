import io
from pathlib import Path
import sys
from types import SimpleNamespace
import zlib

import numpy as np
from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/blackwell"))
import png_stripes as stripes  # noqa: E402


@pytest.mark.parametrize("shape", [(1, 1), (2, 3), (31, 19), (257, 511)])
@pytest.mark.parametrize("workers", [1, 2, 4, 6])
def test_split_deflate_exact_rgb(shape, workers):
    rgb = np.random.default_rng(4).integers(0, 256, (3, *shape), np.uint8).transpose(1, 2, 0)
    before = rgb.copy()
    blob = stripes.encode(rgb, workers)
    with Image.open(io.BytesIO(blob)) as im:
        im.verify()
    with Image.open(io.BytesIO(blob)) as im:
        assert im.mode == "RGB"
        np.testing.assert_array_equal(im, before)
    np.testing.assert_array_equal(rgb, before)


def test_predictor_across_stripes():
    rows = np.tile(np.arange(77, dtype=np.uint8)[:, None, None], (1, 23, 3))
    data = stripes.encode(rows, 4)
    with Image.open(io.BytesIO(data)) as im:
        np.testing.assert_array_equal(im, rows)


def test_only_level_one_rgb_and_recoverable_errors(monkeypatch):
    calls = []

    def prior(img, fmt, depth, space, compression_level):
        calls.append((img.shape[-1], fmt, depth, space, compression_level))
        return b"original"

    mod = SimpleNamespace(_encode_image=prior, _FORMAT_SPECS={("png", "8-bit", 3): {}},
                          _png_pixels=lambda img, spec: img.numpy())
    save = stripes.benchmark_encoder(mod)
    x = torch.ones((3, 2, 3), dtype=torch.uint8)
    assert save(x, "png", "8-bit", "sRGB", 1).startswith(b"\x89PNG")
    assert not calls
    for args in [(x, "png", "16-bit", "sRGB", 1), (x, "png", "8-bit", "sRGB", -1),
                 (x[:, :, :1], "png", "8-bit", "sRGB", 1), (x, "exr", "8-bit", "sRGB", 1)]:
        assert save(*args) == b"original"

    def fail(*args):
        raise zlib.error("failed block")

    monkeypatch.setattr(stripes, "deflate", fail)
    assert save(x, "png", "8-bit", "sRGB", 1) == b"original"
    assert len(calls) == 5
