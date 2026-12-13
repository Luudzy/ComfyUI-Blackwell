"""Isolated detector telemetry. Never change the detector options, SEG list or its order."""
import json
import logging


class Observed:
    def __init__(self, detector, stage):
        self.detector = detector
        self.stage = stage

    def setAux(self, value):
        return self.detector.setAux(value)

    def detect(self, image, threshold, *args, **kwargs):
        result = self.detector.detect(image, threshold, *args, **kwargs)
        items = []
        for seg in result[1]:
            score = seg.confidence
            if hasattr(score, "item"):
                score = score.item()
            items.append({"score": float(score), "bbox": [float(v) for v in seg.bbox]})
        logging.info("Blackwell regions %s", json.dumps(dict(stage=self.stage, threshold=threshold, items=items),
                                                       allow_nan=False))
        return result


class Monitor:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"detector": ("BBOX_DETECTOR",), "stage": (["face", "eye"],)}}

    RETURN_TYPES = ("BBOX_DETECTOR",)
    FUNCTION = "observe"
    CATEGORY = "blackwell/experimental"

    def observe(self, detector, stage):
        return (Observed(detector, stage),)


NODE_CLASS_MAPPINGS = {"BlackwellRegions": Monitor}
