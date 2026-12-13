"""Reuse only the SAM 1 image encoding between boxes in one Impact mask operation."""
import logging
import threading
from types import SimpleNamespace

import numpy as np


class RegionPredictor:
    def __init__(self, original, core):
        self.original = original
        self.core = core
        self.local = threading.local()

    def prepare_device(self):
        self.local.state = None
        self.original.prepare_device()
        self.local.state = SimpleNamespace(model=self.original.model, rgb=None, predictor=None, hits=0, encodes=0)

    def predict(self, image, points, plabs, bbox, threshold):
        state = getattr(self.local, "state", None)
        model = self.original.model
        if (state is None or state.model is not model or model.training or image.dtype != np.uint8
                or image.ndim != 3 or image.shape[-1] != 3):
            self.local.state = None
            return self.original.predict(image, points, plabs, bbox, threshold)
        if state.predictor is None or not np.array_equal(state.rgb, image):
            state.predictor = None
            predictor = self.core.SamPredictor(model)
            predictor.set_image(image, "RGB")
            state.rgb = image.copy()
            state.predictor = predictor
            state.encodes += 1
        else:
            state.hits += 1
        return self.core.sam_predict(state.predictor, points, plabs, bbox, threshold)

    def release_device(self):
        state = getattr(self.local, "state", None)
        self.local.state = None
        if state is not None:
            logging.info("Blackwell SAM encodes=%d hits=%d", state.encodes, state.hits)
            state.predictor = state.rgb = None
        self.original.release_device()


def for_regions(sam, core):
    wrapper = getattr(sam, "sam_wrapper", None)
    if type(wrapper) is not core.SAMWrapper or wrapper.model is not sam or sam.training:
        return sam
    return SimpleNamespace(sam_wrapper=RegionPredictor(wrapper, core))
