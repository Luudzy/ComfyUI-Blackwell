"""Exercise the lifetime of a SAM embedding without a model, a server or CUDA."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/blackwell/experimental_nodes/blackwell_v2"))
from sam_regions import for_regions  # noqa: E402


class Wrapper:
    def __init__(self, model):
        self.model = model
        self.releases = 0

    def prepare_device(self):
        pass

    def release_device(self):
        self.releases += 1

    def predict(self, *_args):
        return "original"


class Predictor:
    def __init__(self, model):
        self.model = model

    def set_image(self, rgb, fmt):
        assert fmt == "RGB"
        self.model.encodes += 1
        self.value = int(rgb.sum())


def decode(predictor, points, labels, box, threshold):
    if box is None:
        raise InterruptedError
    return predictor.value, points, labels, box, threshold


def fixture():
    sam = SimpleNamespace(training=False, encodes=0)
    sam.sam_wrapper = Wrapper(sam)
    core = SimpleNamespace(SAMWrapper=Wrapper, SamPredictor=Predictor, sam_predict=decode)
    return sam, core, for_regions(sam, core).sam_wrapper


def test_shares_pixels_only_and_drops_encoding_at_release():
    sam, _, wrapper = fixture()
    image = np.zeros((5, 7, 3), dtype=np.uint8)
    wrapper.prepare_device()
    for box in ([1, 1, 3, 2], [4, 1, 6, 2]):
        assert wrapper.predict(image.copy(), [box[:2]], [1], box, 0.93) == (0, [box[:2]], [1], box, 0.93)
    assert sam.encodes == 1
    image[0, 0, 0] = 3
    assert wrapper.predict(image, [], [], box, 0.8)[0] == 3
    assert sam.encodes == 2
    wrapper.release_device()
    assert wrapper.local.state is None
    wrapper.prepare_device()
    wrapper.predict(image, [], [], box, 0.8)
    assert sam.encodes == 3
    wrapper.release_device()
    assert sam.sam_wrapper.releases == 2


def test_interrupted_mask_and_unsupported_models():
    sam, core, wrapper = fixture()
    image = np.zeros((5, 7, 3), dtype=np.uint8)
    wrapper.prepare_device()
    with pytest.raises(InterruptedError):
        try:
            wrapper.predict(image, [], [], None, 0.9)
        finally:
            wrapper.release_device()
    assert wrapper.local.state is None
    assert wrapper.predict(image, [], [], None, 0.9) == "original"
    sam.training = True
    assert for_regions(sam, core) is sam
    other = object()
    assert for_regions(other, core) is other


def test_mid_call_model_change_falls_back():
    sam, _, wrapper = fixture()
    image = np.zeros((5, 7, 3), dtype=np.uint8)
    wrapper.prepare_device()
    wrapper.predict(image, [], [], [1, 2, 3, 4], 0.9)
    sam.sam_wrapper.model = SimpleNamespace(training=False, encodes=0)
    assert wrapper.predict(image, [], [], [1, 2, 3, 4], 0.9) == "original"
    assert wrapper.local.state is None
    wrapper.release_device()

def test_sam_benchmark_guards():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/blackwell"))
    from paired_v2 import workflow
    from paired_report import remove_sam, verify_sam
    fixture_path = Path(__file__).resolve().parents[2] / "benchmarks/blackwell/v5-reference.json"
    graph = workflow(fixture_path, "SAM1")
    remove_sam(graph)
    assert graph == workflow(fixture_path, "PNG1")
    log = "Blackwell SAM encodes=1 hits=1"
    assert verify_sam(log, {"refined": 2})["hits"] == 1
    with pytest.raises(ValueError):
        verify_sam(log, {"refined": 1})
    with pytest.raises(ValueError):
        verify_sam(log * 2, {"refined": 2})
