from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "blackwell"))
from paired_report import exclusion, distribution  # noqa: E402
from recover_dm import stages  # noqa: E402


def row(face, eye):
    def stage(n):
        return {"refined": n, "detector": str(n) if n else "(no detections)"}
    return {"face": stage(face), "eye": stage(eye), "total": 44.3, "server_s": 44.0}


@pytest.mark.parametrize("counts", [(0, 0), (1, 0), (0, 1), (1, 1), (1, 2)])
def test_only_matched_work(counts):
    r = row(*counts)
    assert exclusion(r, row(*counts)) is None
    assert exclusion(r, row(counts[0], counts[1] + 1)) == "refinement mismatch"


def test_detected_without_refinement_and_delayed_client():
    r = row(1, 0)
    s = row(1, 0)
    s["eye"]["detector"] = "1 eye"
    assert exclusion(r, s) == "detection without verified refinement"
    s["total"] += 20
    assert exclusion(r, s) == "client/server gap over 1 s"
    assert distribution([1])["iqr_s"] is None


def test_require_decode_after_crop():
    log = "0: 640x448 1 face, 10ms\nsegment upscale for xxx -> (832, 1216)\n24/24\n0: 640x448 (no detections), 11ms"
    with pytest.raises(ValueError):
        stages(log)
    a, b = stages(log.replace("24/24", "24/24\n[Impact Pack] vae decoded"))
    assert a["crops"] == [[832, 1216]]
    assert b["refined"] == 0
